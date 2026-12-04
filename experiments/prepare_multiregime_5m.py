"""
Build the multi-regime 5-minute prepared dataset (2020-01-01 .. 2026-06-06) in rltrade's
native prepared format (alpha101_{split}.npy, labels_{split}.npy, market_{split}.npz, meta.json).

Splits (identical val / test / stress_bear boundaries to initiation, with 1-day embargoes):
  train       : 2020-01-01 -> 2025-01-30  (5.1 yrs: 2020-21 bull, 2022 bear, 2023 range, 2024 bull)
  val         : 2025-02-01 -> 2025-06-29  (149 days, balanced)
  test        : 2025-07-01 -> 2025-10-30  (122 days, held-out)
  stress_bear : 2025-11-01 -> 2026-06-06  (218 days, held-out bear crash)

Features (causal, train-fitted 1%/99% quantile clip -> [-1, 1]):
  - Multi-horizon log returns, realized volatility & vol ratios, EMA trend gaps, bar range/VWAP/flow
  - Cross-asset ETH returns, ETH-BTC spread, ETH taker flow
  - Derivatives: funding rate + changes, OI changes, top/global long-short ratios, taker L/S + has_metrics mask
  - Cyclical time (hour, day-of-week)

Labels (12 scale-invariant ordinal targets in [-1, 1], thresholds fitted on train only):
  - 8 forward log-return horizons: 10m, 30m, 1h, 2h, 4h, 8h, 14h, 24h (max_offset = 288 bars = 24h)
  - 4 forward realized-volatility horizons: 1h, 4h, 12h, 24h

Execution price:
  - `market_{split}.npz["midpoint"]` stores real bar `open` prices so `exec_lag=1` executes
    at `open[i + 1]` (exact next-bar open after bar `i` closes — strictly causal and executable).

Optional tweets (`--tweets bitcoin_tweets_scored.csv`):
  - Adds fresh causal 4-hour tweet signals (`sent_4h`, `risk_4h`, `tail_risk_4h`, `ext_sent_4h`,
    `has_tweets_4h`) available 5 min after each 4h window closes, plus 1-day lagged daily scores.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
for p in (ROOT / "initiation" / "neon" / "code", ROOT):
    if (p / "rltrade").exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from rltrade.labels import LT_Q, GT_Q, seq_to_label

SPLITS = {
    "train": ("2020-01-01 00:00:00+00:00", "2025-01-30 23:55:00+00:00"),
    "val": ("2025-02-01 00:00:00+00:00", "2025-06-29 23:55:00+00:00"),
    "test": ("2025-07-01 00:00:00+00:00", "2025-10-30 23:55:00+00:00"),
    "stress_bear": ("2025-11-01 00:00:00+00:00", "2026-06-06 23:55:00+00:00"),
}
WIN_5M = (2, 4, 6, 12, 24, 48, 72, 120)          # cumulative offsets -> 10m..24h (max 288 bars = 24h)
VOL_HORIZONS_5M = (12, 48, 144, 288)             # 1h, 4h, 12h, 24h forward realized volatility


def build_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Build causal crypto-native 5-minute features from assembled market DataFrame."""
    # Forward-fill tiny exchange maintenance gaps (462 / 676,512 bars) causally for continuous indicators
    close = df["close"].ffill().bfill().astype(np.float64)
    open_ = df["open"].ffill().bfill().astype(np.float64)
    high = df["high"].ffill().bfill().astype(np.float64)
    low = df["low"].ffill().bfill().astype(np.float64)
    vwap = df["vwap"].ffill().bfill().astype(np.float64)
    vol = df["volume"].fillna(0.0).astype(np.float64)
    trades = df["trades"].fillna(0.0).astype(np.float64)
    tflow = df["taker_flow_imb"].fillna(0.0).astype(np.float64)
    rv5 = df["rv_1m_5m"].fillna(0.0).astype(np.float64)

    lc = np.log(np.maximum(close, 1e-12))
    r5 = lc.diff().fillna(0.0)

    feats = {}
    # 1. Multi-horizon log returns (5m, 15m, 1h, 4h, 12h, 24h, 3d, 7d)
    for k, name in ((1, "5m"), (3, "15m"), (12, "1h"), (48, "4h"), (144, "12h"), (288, "24h"), (864, "3d"), (2016, "7d")):
        feats[f"ret_{name}"] = (lc - lc.shift(k)).fillna(0.0)

    # 2. Realized volatility & regime ratios
    feats["rv_1m_5m"] = rv5
    r5_sq = r5 ** 2
    vol_1h = np.sqrt(r5_sq.rolling(12, min_periods=1).mean())
    vol_4h = np.sqrt(r5_sq.rolling(48, min_periods=1).mean())
    vol_24h = np.sqrt(r5_sq.rolling(288, min_periods=1).mean())
    vol_7d = np.sqrt(r5_sq.rolling(2016, min_periods=1).mean())
    feats["vol_1h"] = vol_1h
    feats["vol_4h"] = vol_4h
    feats["vol_24h"] = vol_24h
    feats["vol_7d"] = vol_7d
    feats["vol_ratio_4h_7d"] = np.log((vol_4h + 1e-6) / (vol_7d + 1e-6))
    # Downside semi-volatility (24h)
    feats["down_vol_24h"] = np.sqrt((np.minimum(r5, 0.0) ** 2).rolling(288, min_periods=1).mean())

    # 3. Trend / EMA gaps & bar microstructure
    for k, name in ((12, "1h"), (48, "4h"), (288, "24h"), (2016, "7d")):
        ema = close.ewm(span=k, adjust=False).mean()
        feats[f"gap_ema_{name}"] = lc - np.log(np.maximum(ema, 1e-12))
    feats["bar_range"] = (high - low) / np.maximum(close, 1e-12)
    feats["close_pos"] = np.where(high > low, (close - low) / (high - low) * 2.0 - 1.0, 0.0)
    feats["close_vwap_gap"] = (close - vwap) / np.maximum(close, 1e-12)
    feats["open_gap"] = np.log(np.maximum(open_, 1e-12) / np.maximum(close.shift(1).bfill(), 1e-12))

    # 4. Volume & taker flow
    lv = np.log1p(np.maximum(vol, 0.0))
    feats["log_vol"] = lv
    feats["log_trades"] = np.log1p(np.maximum(trades, 0.0))
    feats["vol_z_24h"] = (lv - lv.rolling(288, min_periods=12).mean()) / (lv.rolling(288, min_periods=12).std() + 1e-6)
    feats["taker_flow_5m"] = tflow
    for k, name in ((12, "1h"), (48, "4h"), (288, "24h")):
        feats[f"taker_flow_{name}"] = tflow.ewm(span=k, adjust=False).mean()

    # 5. Cross-asset ETH
    eth_c = df["eth_close"].ffill().bfill().astype(np.float64)
    eth_lc = np.log(np.maximum(eth_c, 1e-12))
    eth_v = df["eth_volume"].fillna(0.0).astype(np.float64)
    eth_tb = df["eth_taker_buy"].fillna(0.0).astype(np.float64)
    eth_tf = np.where(eth_v > 0, 2.0 * eth_tb / eth_v - 1.0, 0.0)
    for k, name in ((1, "5m"), (12, "1h"), (48, "4h"), (288, "24h")):
        er = (eth_lc - eth_lc.shift(k)).fillna(0.0)
        feats[f"eth_ret_{name}"] = er
        if k >= 12:
            feats[f"eth_minus_btc_{name}"] = er - feats[f"ret_{name}"]
    feats["eth_taker_flow_1h"] = pd.Series(eth_tf, index=df.index).ewm(span=12, adjust=False).mean()

    # 6. Derivatives (funding + futures metrics with explicit availability mask)
    fr = df["funding_rate"].ffill().fillna(0.0).astype(np.float64)
    feats["funding_rate"] = fr
    feats["funding_change_1d"] = (fr - fr.shift(288)).fillna(0.0)
    feats["funding_ema_3d"] = fr.ewm(span=864, adjust=False).mean()

    has_met = df["oi_btc"].notna() & (df["oi_btc"] > 0)
    feats["has_metrics"] = has_met.astype(np.float64)
    oi = df["oi_btc"].where(df["oi_btc"] > 0).ffill()
    loi = np.log(np.maximum(oi, 1e-12))
    feats["oi_change_1h"] = (loi - loi.shift(12)).where(has_met, 0.0).fillna(0.0)
    feats["oi_change_24h"] = (loi - loi.shift(288)).where(has_met, 0.0).fillna(0.0)
    for c, out_c in (("top_ls_accounts", "top_ls_acc_log"),
                     ("top_ls_positions", "top_ls_pos_log"),
                     ("global_ls_accounts", "glob_ls_acc_log"),
                     ("taker_ls_vol_ratio", "taker_ls_log")):
        v = pd.to_numeric(df[c], errors="coerce")
        feats[out_c] = np.log(np.maximum(v, 1e-6)).where(v.notna() & (v > 0), 0.0).fillna(0.0)

    # 7. Cyclical calendar features
    idx = df.index
    hour = idx.hour + idx.minute / 60.0
    dow = idx.dayofweek.astype(np.float64)
    feats["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    feats["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    feats["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    feats["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

    names = list(feats.keys())
    mat = np.column_stack([np.nan_to_num(np.asarray(feats[k], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
                           for k in names])
    return mat, names


def build_vol_labels(close_ary: np.ndarray, horizons=VOL_HORIZONS_5M, max_off=288, thresholds=None):
    """Ordinal forward realized-volatility targets in [-1, 1], thresholds fitted on train only."""
    lc = np.log(np.maximum(close_ary.astype(np.float64), 1e-12))
    r2 = np.diff(lc, prepend=lc[0]) ** 2
    csum = np.concatenate([[0.0], np.cumsum(r2)])
    n = len(close_ary) - max_off
    out, fitted = [], []
    for k, h in enumerate(horizons):
        # forward realized vol over bars [t+1 .. t+h]
        fwd_var = (csum[1 + h: 1 + h + n] - csum[1: 1 + n]) / h
        fwd_vol = np.sqrt(np.maximum(fwd_var, 0.0))
        if thresholds is None:
            lt = np.quantile(fwd_vol, q=LT_Q)
            gt = np.quantile(fwd_vol, q=GT_Q)
        else:
            lt, gt = thresholds[k]
        fitted.append((lt, gt))
        lt_a = np.less(fwd_vol[:, None], lt[None, :]).astype(np.float32).mean(axis=1)
        gt_a = np.greater(fwd_vol[:, None], gt[None, :]).astype(np.float32).mean(axis=1)
        out.append((gt_a - lt_a)[:, None])
    return np.concatenate(out, axis=1).astype(np.float32), fitted


def build_tweet_signals(grid: pd.DatetimeIndex, tweets_csv: Path) -> dict[str, np.ndarray]:
    """Build strictly causal 4-hour tweet snapshot signals + 1-day lagged daily signals."""
    tw = pd.read_csv(tweets_csv, usecols=["created_at", "window_start", "sentiment_score", "risk_score"])
    tw["ws"] = pd.to_datetime(tw["window_start"], utc=True)
    # Each 4h window [ws, ws+4h) becomes available at ws + 4h + 5min (includes scoring latency)
    tw["avail"] = tw["ws"] + pd.Timedelta("4h5min")
    tw["tail_risk"] = (tw["risk_score"] >= 4).astype(np.float32)
    tw["ext_sent"] = ((tw["sentiment_score"] == 5).astype(np.float32) - (tw["sentiment_score"] == 1).astype(np.float32))

    agg4 = tw.groupby("avail").agg(
        sent_4h=("sentiment_score", "mean"),
        risk_4h=("risk_score", "mean"),
        tail_risk_4h=("tail_risk", "mean"),
        ext_sent_4h=("ext_sent", "mean"),
    ).sort_index()
    re4 = agg4.reindex(grid, method="ffill", limit=48)       # valid up to 4h (48 x 5m bars)
    has_4h = re4["sent_4h"].notna().to_numpy(dtype=np.float32)

    # Also 1-day lagged daily means (compatible with EnvConfig state="B"/"C"/"D")
    tw["day"] = pd.to_datetime(tw["created_at"], utc=True).dt.floor("D")
    daily = tw.groupby("day")[["sentiment_score", "risk_score"]].mean().shift(1)
    bar_day = grid.floor("D")
    re_d = daily.reindex(bar_day)

    return {
        "sent_4h": re4["sent_4h"].fillna(3.0).to_numpy(dtype=np.float32),
        "risk_4h": re4["risk_4h"].fillna(1.5).to_numpy(dtype=np.float32),
        "tail_risk_4h": re4["tail_risk_4h"].fillna(0.0).to_numpy(dtype=np.float32),
        "ext_sent_4h": re4["ext_sent_4h"].fillna(0.0).to_numpy(dtype=np.float32),
        "has_tweets_4h": has_4h,
        "sentiment_score": re_d["sentiment_score"].fillna(3.0).to_numpy(dtype=np.float32),
        "risk_score": re_d["risk_score"].fillna(1.5).to_numpy(dtype=np.float32),
    }


def build_tweet_signals_from_4h_csv(grid: pd.DatetimeIndex, tweets_4h_csv: Path) -> dict[str, np.ndarray]:
    """Load pre-aggregated privacy-safe 4-hour tweet signals (avail_utc, sent_4h, risk_4h, tail_risk_4h, ext_sent_4h)."""
    agg4 = pd.read_csv(tweets_4h_csv, parse_dates=["avail_utc"]).set_index("avail_utc").sort_index()
    if agg4.index.tz is None:
        agg4.index = agg4.index.tz_localize("UTC")
    # Causal 72h EMAs for composite stress (derived strictly from v2 4h columns if present)
    if "bear_clean_eng" in agg4.columns and "bear_ema72h" not in agg4.columns:
        agg4["bear_ema72h"] = agg4["bear_clean_eng"].ewm(span=18, adjust=False).mean()
    if "sent_clean_eng" in agg4.columns and "sent_ema72h" not in agg4.columns:
        agg4["sent_ema72h"] = agg4["sent_clean_eng"].ewm(span=18, adjust=False).mean()
    re4 = agg4.reindex(grid, method="ffill", limit=48)       # valid up to 4h (48 x 5m bars)
    has_4h = re4["sent_4h"].notna().to_numpy(dtype=np.float32)

    # Also compute 1-day lagged daily averages from the 4h windows
    daily = agg4[["sent_4h", "risk_4h"]].resample("1D").mean().shift(1)
    re_d = daily.reindex(grid.floor("D"))

    out = {
        "sent_4h": re4["sent_4h"].fillna(3.0).to_numpy(dtype=np.float32),
        "risk_4h": re4["risk_4h"].fillna(1.5).to_numpy(dtype=np.float32),
        "tail_risk_4h": re4["tail_risk_4h"].fillna(0.0).to_numpy(dtype=np.float32),
        "ext_sent_4h": re4["ext_sent_4h"].fillna(0.0).to_numpy(dtype=np.float32),
        "has_tweets_4h": has_4h,
        "sentiment_score": re_d["sent_4h"].fillna(3.0).to_numpy(dtype=np.float32),
        "risk_score": re_d["risk_4h"].fillna(1.5).to_numpy(dtype=np.float32),
    }
    # Pass through any additional denoised v2 columns (e.g. risk_ema24h, tail_ema72h, sent_ema24h)
    for col in agg4.columns:
        if col in out or col == "tweet_count_4h":
            continue
        default = 3.0 if col.startswith("sent") else (1.5 if col.startswith("risk") else 0.0)
        out[col] = re4[col].fillna(default).to_numpy(dtype=np.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", default="market_data/BTC_5m_2020-01-01_2026-06-06.csv.gz")
    ap.add_argument("--tweets", default="bitcoin_tweets_scored.csv", help="Optional raw scored tweets CSV")
    ap.add_argument("--tweets-4h", default="", help="Optional pre-aggregated 4h tweet signals CSV (tweets_4h_signals.csv)")
    ap.add_argument("--out", default="initiation/data/prepared_5m_multiregime")
    args = ap.parse_args()

    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.market} ...")
    df = pd.read_csv(args.market, parse_dates=["bar_start"]).set_index("bar_start").sort_index()
    feats_raw, names = build_features(df)
    vol_24h_idx = names.index("vol_24h")
    vol_24h_raw = feats_raw[:, vol_24h_idx].astype(np.float32)
    print(f"Built {len(names)} causal features across {len(df):,} 5m bars.")

    # Slice splits
    split_masks = {s: (df.index >= pd.Timestamp(a)) & (df.index <= pd.Timestamp(b)) for s, (a, b) in SPLITS.items()}
    tr_mask = split_masks["train"]

    # Train-only 1%/99% quantile clip -> [-1, 1]
    tr_x = feats_raw[tr_mask]
    lo = np.quantile(tr_x, 0.01, axis=0)
    hi = np.quantile(tr_x, 0.99, axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    feats_norm = (2.0 * (np.clip(feats_raw, lo, hi) - lo) / span - 1.0).astype(np.float16)
    dead = [names[i] for i in range(len(names)) if hi[i] <= lo[i]]
    np.savez(out / "norm.npz", lo=lo, hi=hi, names=np.array(names))

    # Optional fresh 4-hour tweet signals (prefer --tweets-4h, fall back to --tweets)
    tw_4h_path = Path(args.tweets_4h) if args.tweets_4h else None
    tw_path = Path(args.tweets) if args.tweets else None
    tw_sigs = {}
    if tw_4h_path and tw_4h_path.exists():
        print(f"Joining pre-aggregated 4-hour causal tweet signals from {tw_4h_path} ...")
        tw_sigs = build_tweet_signals_from_4h_csv(df.index, tw_4h_path)
    elif tw_path and tw_path.exists():
        print(f"Joining fresh 4-hour causal tweet signals from {tw_path} ...")
        tw_sigs = build_tweet_signals(df.index, tw_path)

    # Labels (8 log-return + 4 forward-vol = 12 targets), thresholds fitted on train only
    close_ff = df["close"].ffill().bfill().to_numpy(dtype=np.float64)
    open_ff = df["open"].ffill().bfill().to_numpy(dtype=np.float64)
    spread_ff = (df["high"].ffill().bfill() - df["low"].ffill().bfill()).to_numpy(dtype=np.float64)
    time_ns = df.index.as_unit("ns").astype("int64").to_numpy()

    ret_thr, vol_thr = None, None
    split_meta = {}
    for s in ("train", "val", "test", "stress_bear"):
        m = split_masks[s]
        x_s = feats_norm[m]
        c_s = close_ff[m]
        o_s = open_ff[m]
        sp_s = spread_ff[m]
        t_s = time_ns[m]

        y_ret, thr_r = seq_to_label(c_s, win_sizes=WIN_5M, thresholds=ret_thr, mode="log")
        y_vol, thr_v = build_vol_labels(c_s, horizons=VOL_HORIZONS_5M, max_off=sum(WIN_5M), thresholds=vol_thr)
        if s == "train":
            ret_thr, vol_thr = thr_r, thr_v
        y_s = np.concatenate([y_ret, y_vol], axis=1).astype(np.float32)

        np.save(out / f"alpha101_{s}.npy", x_s)
        np.save(out / f"labels_{s}.npy", y_s)
        extra_tw = {k: v[m] for k, v in tw_sigs.items()}
        # midpoint stores real bar `open` so exec_lag=1 executes at exact next-bar open[i+1]
        np.savez(out / f"market_{s}.npz", midpoint=o_s, close=c_s, spread=sp_s, time_ns=t_s,
                 vol_24h=vol_24h_raw[m], **extra_tw)

        bh_ret = 100.0 * (o_s[-1] / o_s[0] - 1.0)
        split_meta[s] = {
            "rows": int(m.sum()),
            "labelled_rows": int(len(y_s)),
            "start": str(df.index[m][0]),
            "end": str(df.index[m][-1]),
            "btc_return_pct": round(float(bh_ret), 2),
        }
        print(f"  {s:11s}: rows={m.sum():7,d}, labelled={len(y_s):7,d}, B&H={bh_ret:+7.2f}%, x_nan={int(np.isnan(x_s).sum())}")

    meta = {
        "bar_minutes": 5,
        "n_inputs": len(names),
        "inputs": names,
        "dead_inputs_on_train": dead,
        "n_targets": 12,
        "return_win_sizes_5m": list(WIN_5M),
        "vol_horizons_5m": list(VOL_HORIZONS_5M),
        "label_mode": "log_return + forward_realized_vol",
        "execution_price": "market_*.npz['midpoint'] holds real bar open so exec_lag=1 fills at next bar open",
        "tweet_signals": sorted(tw_sigs.keys()),
        "splits": split_meta,
        "seconds": round(time.time() - t0, 1),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Done in {meta['seconds']}s -> {out.resolve()} (dead inputs: {dead})")


if __name__ == "__main__":
    main()
