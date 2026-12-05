"""E32: Full 11.1-Month Unseen OOS, Transaction-Cost Sensitivity (4-60 bps), & Zero-Shot Cross-Asset Transfer (ETH, SOL).

Zero RL retraining, zero API cost (~4 min on Colab CPU).

Module 1 — Expanded Full Unseen OOS (`full_oos`: Jul 1, 2025 -> Jun 6, 2026 = 11.1 months, 8,110 hourly bars):
  Chronological union of unseen `test` (Jul-Oct 2025) and `stress_bear` (Nov 2025-Jun 2026) with
  Politis & Romano (1994) stationary block-bootstrap (B=2000, 24h blocks) across ALL classical quant baselines,
  Stage-1 GRU rule, VADER (non-LLM), and DeepSeek-V3 LLM (E29 Per-Tweet & E30 Window-Synth).

Module 2 — Transaction-Cost Sensitivity Sweep (`0.04%, 0.10%, 0.24% [base], 0.40%, 0.60%` round-trip):
  Frozen val-selected policies (zero re-tuning per cost tier) evaluated across realistic exchange fee +
  slippage tiers on `test`, `stress_bear`, and `full_oos`.

Module 3 — Zero-Shot Cross-Asset Generalization to `ETH/USDT`, `SOL/USDT`, & Equal-Weight `(BTC+ETH+SOL)` Basket:
  Real Binance Vision 5m spot klines (2024-01-01 -> 2026-06-06, 255,744 bars each).
  Tests ZERO-SHOT transfer of the BTC-calibrated DeepSeek-V3 macro-crypto stress overlay AND frozen BTC RL+LLM
  timing signal onto ETH, SOL, and the 3-asset basket (zero ETH/SOL tuning, zero extra tweets, zero API cost)
  against target-asset Buy&Hold, VolTarget, TSMOM, TrailingStop, E_vol, and VADER with B=2000 block-bootstrap.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch as th

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from rltrade import seeding
from rltrade.env import EnvConfig, Market
from rltrade.metrics import compute_metrics
from rltrade.runner import load_saved

import run_e31_conference_baselines as e31

SPLITS = ("val", "test", "stress_bear")
COST_GRID_RT_PCT = (0.04, 0.10, 0.24, 0.40, 0.60)  # round-trip % -> cost_rate = rt_pct / 200.0


def _combine_oos_bt(bt_test: dict, bt_bear: dict, ppy: float,
                    avg_pos_test: float, avg_pos_bear: float,
                    n_trades_test: int, n_trades_bear: int) -> tuple[dict, dict]:
    """Chronological union of unseen test (Jul-Oct 2025) + stress_bear (Nov 2025-Jun 2026) = 11.1 months."""
    r1 = np.asarray(bt_test["returns"], dtype=np.float64)
    r2 = np.asarray(bt_bear["returns"], dtype=np.float64)
    r = np.concatenate([r1, r2])
    eq = np.concatenate([[1.0], np.cumprod(1.0 + r)])
    bt = {
        "returns": r,
        "level": np.concatenate([bt_test["level"], bt_bear["level"]]),
        "traded": np.concatenate([bt_test["traded"], bt_bear["traded"]]),
        "cost": np.concatenate([bt_test["cost"], bt_bear["cost"]]),
        "time_ns": np.concatenate([bt_test["time_ns"], bt_bear["time_ns"]]),
        "equity": eq,
    }
    m = compute_metrics(bt, ppy)
    m["num_trades"] = int(n_trades_test + n_trades_bear)
    w_pos = (len(r1) * avg_pos_test + len(r2) * avg_pos_bear) / max(len(r), 1)
    m = e31._enrich_metrics(m, bt, ppy, float(w_pos))
    return m, bt


def _select_btc_caps(agents: list, mode: str, markets: dict, sigs: dict, base_cfg: EnvConfig) -> dict:
    """Select exact E31 Part B gate parameters strictly on BTC `val`, returning {policy: {sp: cap_vec}}."""
    tr_has = sigs["train"]["has_tweets_4h"] > 0.5
    dev = markets["val"].device

    def _sel_bin(key):
        grid = [(q, cap) for q in e31.QS_BIN for cap in (0, 1)]
        thrs = [float(np.quantile(sigs["train"][key][tr_has], q)) for q, _ in grid]
        vs = sigs["val"][key]
        cmat = th.tensor(np.column_stack([np.where(vs > t, c, 2) for t, (_, c) in zip(thrs, grid)]), dtype=th.long, device=dev)
        mv = e31.run_capped_batch(agents, markets["val"], base_cfg, mode=mode, cap_matrix=cmat)
        bi = max(range(len(grid)), key=lambda i: (mv[i]["sharpe"], -mv[i]["max_drawdown_pct"]))
        return grid[bi][0], thrs[bi], grid[bi][1]

    def _sel_grd(key):
        grid = [(ql, qh) for ql in e31.Q_LO_GRID for qh in e31.Q_HI_GRID if ql < qh]
        pairs = [(float(np.quantile(sigs["train"][key][tr_has], ql)), float(np.quantile(sigs["train"][key][tr_has], qh))) for ql, qh in grid]
        vs = sigs["val"][key]
        cmat = th.tensor(np.column_stack([np.where(vs >= t_h, 0, np.where(vs >= t_l, 1, 2)) for t_l, t_h in pairs]), dtype=th.long, device=dev)
        mv = e31.run_capped_batch(agents, markets["val"], base_cfg, mode=mode, cap_matrix=cmat)
        bi = max(range(len(grid)), key=lambda i: (mv[i]["sharpe"], -mv[i]["max_drawdown_pct"]))
        return grid[bi][0], grid[bi][1], pairs[bi][0], pairs[bi][1]

    _, thr_v, cap_v = _sel_bin("vol_24h")
    _, thr_vb, cap_vb = _sel_bin("vader_tail72")
    _, _, tl_vs, th_vs = _sel_grd("vader_stress")
    _, _, tl_ds, th_ds = _sel_grd("ds_pt_stress")
    _, _, tl_ws, th_ws = _sel_grd("ds_ws_stress")

    vol_fn = lambda sp: np.where(sigs[sp]["vol_24h"] > thr_v, cap_v, 2)
    vad_fn = lambda sp: np.where(sigs[sp]["vader_stress"] >= th_vs, 0, np.where(sigs[sp]["vader_stress"] >= tl_vs, 1, 2))
    ds_fn = lambda sp: np.where(sigs[sp]["ds_pt_stress"] >= th_ds, 0, np.where(sigs[sp]["ds_pt_stress"] >= tl_ds, 1, 2))
    ws_fn = lambda sp: np.where(sigs[sp]["ds_ws_stress"] >= th_ws, 0, np.where(sigs[sp]["ds_ws_stress"] >= tl_ws, 1, 2))

    pol_fns = {
        "A_base": None,
        "E_vol_gate": vol_fn,
        "VADER_bin_tail72": lambda sp: np.where(sigs[sp]["vader_tail72"] > thr_vb, cap_vb, 2),
        "VADER_grd_stress": vad_fn,
        "VADER_combo_vol": lambda sp: np.minimum(vol_fn(sp), vad_fn(sp)),
        "DS_PT_grd_stress": ds_fn,
        "DS_combo_grd_tb": lambda sp: np.minimum(vol_fn(sp), ds_fn(sp)),
        "DS_WS_grd_s72h": ws_fn,
    }
    return {p: {sp: (None if fn is None else fn(sp)) for sp in SPLITS} for p, fn in pol_fns.items()}


def _bt_to_5m_weights(bt: dict, n_bars: int, step_gap: int, max_pos: int) -> np.ndarray:
    """Expand hourly backtest levels {0,1,2} to a 5m weight array in {0.0, 0.5, 1.0}."""
    w = np.zeros(n_bars, dtype=np.float64)
    lvl = bt["level"]
    for t in range(len(lvl)):
        i0 = t * step_gap
        if i0 < n_bars:
            w[i0:min(i0 + step_gap, n_bars)] = float(lvl[t]) / float(max_pos)
    return w


def _load_asset_splits(csv_gz: Path, npz_btc: dict) -> dict[str, dict]:
    """Load real Binance 5m ETH/SOL spot CSV and align timestamps 1-to-1 with BTC splits."""
    df = pd.read_csv(csv_gz)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.set_index("timestamp").sort_index()
    close = df["close"].ffill().bfill().astype(np.float64)
    open_ = df["open"].ffill().bfill().astype(np.float64)
    lc = np.log(np.maximum(close, 1e-12))
    r5 = lc.diff().fillna(0.0)
    vol_24h = pd.Series(np.sqrt((r5 ** 2).rolling(288, min_periods=1).mean()), index=df.index)

    out = {}
    # train (2024-01-01 .. 2025-01-30) for target-asset volatility quantiles
    sub_tr = df.loc["2024-01-01 00:00:00+00:00":"2025-01-30 23:55:00+00:00"]
    out["train"] = {
        "price": sub_tr["open"].ffill().bfill().to_numpy(dtype=np.float64),
        "time_ns": sub_tr.index.asi8.astype(np.int64),
        "vol_24h": vol_24h.loc["2024-01-01 00:00:00+00:00":"2025-01-30 23:55:00+00:00"].to_numpy(dtype=np.float64),
    }
    for sp in SPLITS:
        tns = npz_btc[sp]["time_ns"]
        ts_idx = pd.to_datetime(tns, unit="ns", utc=True)
        out[sp] = {
            "price": open_.reindex(ts_idx).ffill().bfill().to_numpy(dtype=np.float64),
            "time_ns": tns,
            "vol_24h": vol_24h.reindex(ts_idx).ffill().bfill().to_numpy(dtype=np.float64),
        }
    return out


def _calibrate_classical_on_asset(a_splits: dict, cfg: EnvConfig) -> dict:
    """Calibrate target-asset Buy&Hold, VolTarget, TSMOM, TrailingStop, E_vol strictly on target train/val."""
    tr_v24 = a_splits["train"]["vol_24h"]
    val_v24 = np.maximum(a_splits["val"]["vol_24h"], 1e-8)
    val_p, val_t = a_splits["val"]["price"], a_splits["val"]["time_ns"]
    res = {}

    # 1. Buy_and_Hold
    res["Buy_and_Hold"] = {
        sp: e31.run_continuous_weights(a_splits[sp]["price"], a_splits[sp]["time_ns"], np.ones(len(a_splits[sp]["price"])), cfg)
        for sp in SPLITS
    }

    # 2. VolTarget_BH & VolTarget_Cont
    vt_qs = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.75)
    vt_sigs = [float(np.quantile(tr_v24, q)) for q in vt_qs]
    best_bh, best_ct = None, None
    for q, s in zip(vt_qs, vt_sigs):
        w_c = np.clip(s / val_v24, 0.0, 1.0)
        w_b = np.where(w_c >= 0.75, 1.0, np.where(w_c >= 0.25, 0.5, 0.0))
        mb, _ = e31.run_continuous_weights(val_p, val_t, w_b, cfg)
        mc, _ = e31.run_continuous_weights(val_p, val_t, w_c, cfg)
        if best_bh is None or (mb["sharpe"], -mb["max_drawdown_pct"]) > best_bh[0]:
            best_bh = ((mb["sharpe"], -mb["max_drawdown_pct"]), s)
        if best_ct is None or (mc["sharpe"], -mc["max_drawdown_pct"]) > best_ct[0]:
            best_ct = ((mc["sharpe"], -mc["max_drawdown_pct"]), s)
    s_bh, s_ct = best_bh[1], best_ct[1]
    res["VolTarget_BH"] = {
        sp: e31.run_continuous_weights(
            a_splits[sp]["price"], a_splits[sp]["time_ns"],
            np.where(np.clip(s_bh / np.maximum(a_splits[sp]["vol_24h"], 1e-8), 0.0, 1.0) >= 0.75, 1.0,
                     np.where(np.clip(s_bh / np.maximum(a_splits[sp]["vol_24h"], 1e-8), 0.0, 1.0) >= 0.25, 0.5, 0.0)),
            cfg,
        ) for sp in SPLITS
    }
    res["VolTarget_Cont"] = {
        sp: e31.run_continuous_weights(
            a_splits[sp]["price"], a_splits[sp]["time_ns"],
            np.clip(s_ct / np.maximum(a_splits[sp]["vol_24h"], 1e-8), 0.0, 1.0),
            cfg,
        ) for sp in SPLITS
    }

    # 3. TSMOM_EMA (warm-started strictly causally train -> val -> test -> stress_bear)
    spans_h = (24, 48, 72, 168, 336, 720)
    order = ("train", "val", "test", "stress_bear")
    cat = pd.Series(np.concatenate([a_splits[s]["price"] for s in order]))
    lens = [len(a_splits[s]["price"]) for s in order]
    offs = np.cumsum([0] + lens)
    emas = {s: {} for s in order}
    for sh in spans_h:
        em = cat.ewm(span=sh * 12, adjust=False).mean().to_numpy()
        for i, s in enumerate(order):
            emas[s][sh] = em[offs[i]:offs[i + 1]]
    best_ts = None
    for sh in spans_h:
        w = (val_p > emas["val"][sh]).astype(np.float64)
        m, _ = e31.run_continuous_weights(val_p, val_t, w, cfg)
        if best_ts is None or (m["sharpe"], -m["max_drawdown_pct"]) > best_ts[0]:
            best_ts = ((m["sharpe"], -m["max_drawdown_pct"]), sh)
    sh_b = best_ts[1]
    res["TSMOM_EMA"] = {
        sp: e31.run_continuous_weights(a_splits[sp]["price"], a_splits[sp]["time_ns"],
                                       (a_splits[sp]["price"] > emas[sp][sh_b]).astype(np.float64), cfg)
        for sp in SPLITS
    }

    # 4. TrailingStop_BH
    best_sl = None
    for st in (0.03, 0.05, 0.08, 0.10, 0.15):
        for cd in (24, 72, 168):
            w = e31.build_trailing_stop_caps(val_p, st, cd).astype(np.float64) / 2.0
            m, _ = e31.run_continuous_weights(val_p, val_t, w, cfg)
            if best_sl is None or (m["sharpe"], -m["max_drawdown_pct"]) > best_sl[0]:
                best_sl = ((m["sharpe"], -m["max_drawdown_pct"]), (st, cd))
    st_b, cd_b = best_sl[1]
    res["TrailingStop_BH"] = {
        sp: e31.run_continuous_weights(
            a_splits[sp]["price"], a_splits[sp]["time_ns"],
            e31.build_trailing_stop_caps(a_splits[sp]["price"], st_b, cd_b).astype(np.float64) / 2.0, cfg,
        ) for sp in SPLITS
    }

    # 5. E_vol_gate (target asset's own vol gate)
    best_ev = None
    for q in e31.QS_BIN:
        th_v = float(np.quantile(tr_v24, q))
        for cap_w in (0.0, 0.5):
            w = np.where(val_v24 > th_v, cap_w, 1.0)
            m, _ = e31.run_continuous_weights(val_p, val_t, w, cfg)
            if best_ev is None or (m["sharpe"], -m["max_drawdown_pct"]) > best_ev[0]:
                best_ev = ((m["sharpe"], -m["max_drawdown_pct"]), (th_v, cap_w))
    th_ev, cap_ev = best_ev[1]
    res["E_vol_gate"] = {
        sp: e31.run_continuous_weights(a_splits[sp]["price"], a_splits[sp]["time_ns"],
                                       np.where(a_splits[sp]["vol_24h"] > th_ev, cap_ev, 1.0), cfg)
        for sp in SPLITS
    }

    # Add full_oos for each classical baseline
    for pol in list(res.keys()):
        m_te, bt_te = res[pol]["test"]
        m_be, bt_be = res[pol]["stress_bear"]
        res[pol]["full_oos"] = _combine_oos_bt(
            bt_te, bt_be, cfg.periods_per_year,
            m_te["avg_pos_pct"], m_be["avg_pos_pct"],
            m_te["num_trades"], m_be["num_trades"],
        )
    return res


def main():
    ap = argparse.ArgumentParser(description="E32: Full 11.1m OOS, Cost Sensitivity, & ETH/SOL Zero-Shot Transfer")
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--e25-dir", required=True)
    ap.add_argument("--gru-dir", default="")
    ap.add_argument("--eth-csv", required=True)
    ap.add_argument("--sol-csv", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--bootstrap-b", type=int, default=2000)
    ap.add_argument("--local-only", action="store_true")
    args = ap.parse_args()

    prep_dir = Path(args.prepared)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    e25_root = Path(args.e25_dir)
    gru_dir = Path(args.gru_dir) if args.gru_dir else (e25_root / "gru_5m_dim8_oof_s0")
    dev = seeding.pick_device(args.device)

    npz = {sp: np.load(prep_dir / f"market_{sp}.npz") for sp in ("train",) + SPLITS}
    base_cfg = EnvConfig(
        state="A", factor_dim=8, bar_minutes=5, step_gap=12,
        allow_short=False, max_position=2, holding_norm_bars=288,
        reward="drawdown_penalized", reward_scale=100.0, reward_kwargs={"lam": 0.5},
    )
    markets = {sp: Market(prep_dir, gru_dir, sp, base_cfg, dev) for sp in SPLITS}
    sigs = e31.build_nlp_signals(npz)

    # =========================================================================
    # MODULE 1: BTC FULL 11.1-MONTH UNSEEN OOS (Jul 2025 -> Jun 2026)
    # =========================================================================
    print("\n" + "=" * 78, flush=True)
    print("MODULE 1: BTC FULL 11.1-MONTH UNSEEN OOS (Jul 1, 2025 -> Jun 6, 2026)", flush=True)
    print("=" * 78, flush=True)

    df_cls, cls_bts = e31.run_part_a_classical_baselines(npz, markets, gru_dir, base_cfg)
    cls_fo_bts = {}
    full_oos_rows = []
    cls_pols = ("Buy_and_Hold", "VolTarget_BH", "VolTarget_Cont", "TSMOM_EMA", "TrailingStop_BH", "Stage1_GRU_Rule")
    for pol in cls_pols:
        r_te = df_cls[(df_cls["policy"] == pol) & (df_cls["split"] == "test")].iloc[0]
        r_be = df_cls[(df_cls["policy"] == pol) & (df_cls["split"] == "stress_bear")].iloc[0]
        m_fo, bt_fo = _combine_oos_bt(
            cls_bts[(pol, "test")], cls_bts[(pol, "stress_bear")], base_cfg.periods_per_year,
            float(r_te["avg_pos_pct"]), float(r_be["avg_pos_pct"]),
            int(r_te["num_trades"]), int(r_be["num_trades"]),
        )
        cls_fo_bts[pol] = bt_fo
        full_oos_rows.append({"family": "classical", "split": "full_oos", "policy": pol, **m_fo})

    # Load frozen Arm A active seeds (s0..s3) unless --local-only
    ag_list = []
    if not args.local_only:
        bh_val_sh = float(df_cls[(df_cls["policy"] == "Buy_and_Hold") & (df_cls["split"] == "val")]["sharpe"].iloc[0])
        kept = []
        for s in range(5):
            rdir = e25_root / "rl" / "models" / "e25_1h_dd" / f"ddqn_A_drawdown_penalized_long_cash_g2_s{s}"
            if not (rdir / "metrics.json").exists():
                continue
            row = json.loads((rdir / "metrics.json").read_text())["row"]
            if float(row["val_sharpe"]) > bh_val_sh:
                _, ag, _, _, _ = load_saved(rdir, device=str(dev), use_fallback=False)
                ag.q.eval()
                ag_list.append(ag)
                kept.append(s)
        print(f"Loaded {len(ag_list)} active Arm A seeds: {kept}", flush=True)

    families = [("buy_and_hold", "buy_and_hold", [])] if args.local_only else [
        ("A_zscore", "zscore", ag_list),
        ("A_vote", "vote", ag_list),
        ("buy_and_hold", "buy_and_hold", []),
    ]

    fam_caps = {}
    fam_bts = {}
    fam_mets = {}
    boot_fo_rows = []

    for fam_name, mode, fam_ags in families:
        print(f"  Evaluating BTC family {fam_name} on full_oos ...", flush=True)
        sel = _select_btc_caps(fam_ags, mode, markets, sigs, base_cfg)
        fam_caps[fam_name] = sel
        fam_bts[fam_name] = {}
        fam_mets[fam_name] = {}
        for pol, sp_caps in sel.items():
            fam_bts[fam_name][pol] = {}
            fam_mets[fam_name][pol] = {}
            for sp in SPLITS:
                c = sp_caps[sp]
                cmat = None if c is None else th.tensor(c[:, None], dtype=th.long, device=dev)
                ms, bts = e31.run_capped_batch(fam_ags, markets[sp], base_cfg, mode=mode, cap_matrix=cmat, return_bts=True)
                fam_mets[fam_name][pol][sp] = ms[0]
                fam_bts[fam_name][pol][sp] = bts[0]
            m_te, m_be = fam_mets[fam_name][pol]["test"], fam_mets[fam_name][pol]["stress_bear"]
            m_fo, bt_fo = _combine_oos_bt(
                fam_bts[fam_name][pol]["test"], fam_bts[fam_name][pol]["stress_bear"], base_cfg.periods_per_year,
                m_te["avg_pos_pct"], m_be["avg_pos_pct"], m_te["num_trades"], m_be["num_trades"],
            )
            fam_mets[fam_name][pol]["full_oos"] = m_fo
            fam_bts[fam_name][pol]["full_oos"] = bt_fo
            full_oos_rows.append({"family": fam_name, "split": "full_oos", "policy": pol, **m_fo})

        for cand in ("DS_combo_grd_tb", "DS_PT_grd_stress", "DS_WS_grd_s72h"):
            rc = fam_bts[fam_name][cand]["full_oos"]["returns"]
            bases = [
                ("VADER_grd_stress", fam_bts[fam_name]["VADER_grd_stress"]["full_oos"]["returns"]),
                ("VADER_combo_vol", fam_bts[fam_name]["VADER_combo_vol"]["full_oos"]["returns"]),
                ("E_vol_gate", fam_bts[fam_name]["E_vol_gate"]["full_oos"]["returns"]),
                ("A_base", fam_bts[fam_name]["A_base"]["full_oos"]["returns"]),
            ] + [(p, cls_fo_bts[p]["returns"]) for p in cls_pols]
            for bname, rb in bases:
                st = e31.block_bootstrap_pvalue(rc, rb, base_cfg.periods_per_year, n_boot=args.bootstrap_b, mean_block=24, seed=42)
                boot_fo_rows.append({"asset": "BTC", "family": fam_name, "split": "full_oos", "cand": cand, "base": bname, **st})

    df_fo = pd.DataFrame(full_oos_rows)
    df_fo.to_csv(out_root / "btc_full_oos_summary.csv", index=False)
    df_bfo = pd.DataFrame(boot_fo_rows)
    df_bfo.to_csv(out_root / "btc_full_oos_bootstrap.csv", index=False)

    # =========================================================================
    # MODULE 2: TRANSACTION-COST SENSITIVITY SWEEP (0.04% .. 0.60% RT) ON BTC
    # =========================================================================
    print("\n" + "=" * 78, flush=True)
    print("MODULE 2: BTC TRANSACTION-COST SENSITIVITY (0.04% .. 0.60% RT)", flush=True)
    print("=" * 78, flush=True)

    # Extract fixed 5m weight trajectories for classical baselines from base_cfg bts (exact identical trades!)
    cls_weights_btc = {}
    for pol in cls_pols:
        cls_weights_btc[pol] = {}
        for sp in ("test", "stress_bear"):
            pr = npz[sp]["midpoint"].astype(np.float64)
            if pol == "VolTarget_Cont":
                # Reconstruct exact continuous weights using selected q from df_cls
                q_str = str(df_cls[(df_cls["policy"] == "VolTarget_Cont") & (df_cls["split"] == "val")]["params"].iloc[0])
                q_v = float(q_str.split("=")[1])
                tr_has = npz["train"]["has_tweets_4h"] > 0.5
                s_vtc = float(np.quantile(npz["train"]["vol_24h"][tr_has].astype(np.float64), q_v))
                cls_weights_btc[pol][sp] = np.clip(s_vtc / np.maximum(npz[sp]["vol_24h"].astype(np.float64), 1e-8), 0.0, 1.0)
            else:
                cls_weights_btc[pol][sp] = _bt_to_5m_weights(cls_bts[(pol, sp)], len(pr), base_cfg.step_gap, base_cfg.max_position)

    cost_rows = []
    for rt_pct in COST_GRID_RT_PCT:
        cr = rt_pct / 200.0
        cfg_c = EnvConfig(
            state="A", factor_dim=8, bar_minutes=5, step_gap=12, fee_rate=cr, slippage=0.0,
            allow_short=False, max_position=2, holding_norm_bars=288,
            reward="drawdown_penalized", reward_scale=100.0, reward_kwargs={"lam": 0.5},
        )
        # Classical baselines
        for pol in cls_pols:
            sp_r = {}
            for sp in ("test", "stress_bear"):
                sp_r[sp] = e31.run_continuous_weights(npz[sp]["midpoint"].astype(np.float64), npz[sp]["time_ns"], cls_weights_btc[pol][sp], cfg_c)
            m_te, bt_te = sp_r["test"]
            m_be, bt_be = sp_r["stress_bear"]
            sp_r["full_oos"] = _combine_oos_bt(bt_te, bt_be, cfg_c.periods_per_year, m_te["avg_pos_pct"], m_be["avg_pos_pct"], m_te["num_trades"], m_be["num_trades"])
            for sp in ("test", "stress_bear", "full_oos"):
                cost_rows.append({"rt_cost_pct": rt_pct, "family": "classical", "policy": pol, "split": sp, **sp_r[sp][0]})

        # Frozen RL + LLM / VADER / Vol policies: RL observations depend only on [level, hold_time, factors],
        # NOT fee_rate, so the exact hourly weight trajectory is bit-identical across fee tiers (~500x faster!).
        for fam_name, mode, fam_ags in families:
            for pol in ("A_base", "E_vol_gate", "VADER_grd_stress", "VADER_combo_vol",
                        "DS_PT_grd_stress", "DS_combo_grd_tb", "DS_WS_grd_s72h"):
                sp_r = {}
                for sp in ("test", "stress_bear"):
                    pr = npz[sp]["midpoint"].astype(np.float64)
                    w = _bt_to_5m_weights(fam_bts[fam_name][pol][sp], len(pr), base_cfg.step_gap, base_cfg.max_position)
                    sp_r[sp] = e31.run_continuous_weights(pr, npz[sp]["time_ns"], w, cfg_c)
                m_te, bt_te = sp_r["test"]
                m_be, bt_be = sp_r["stress_bear"]
                sp_r["full_oos"] = _combine_oos_bt(bt_te, bt_be, cfg_c.periods_per_year, m_te["avg_pos_pct"], m_be["avg_pos_pct"], m_te["num_trades"], m_be["num_trades"])
                for sp in ("test", "stress_bear", "full_oos"):
                    cost_rows.append({"rt_cost_pct": rt_pct, "family": fam_name, "policy": pol, "split": sp, **sp_r[sp][0]})

    df_cost = pd.DataFrame(cost_rows)
    df_cost.to_csv(out_root / "btc_cost_sensitivity.csv", index=False)

    # =========================================================================
    # MODULE 3: ZERO-SHOT CROSS-ASSET TRANSFER (ETH/USDT, SOL/USDT, 3-ASSET BASKET)
    # =========================================================================
    print("\n" + "=" * 78, flush=True)
    print("MODULE 3: ZERO-SHOT CROSS-ASSET TRANSFER (ETH, SOL, & 3-ASSET BASKET)", flush=True)
    print("=" * 78, flush=True)

    eth_splits = _load_asset_splits(Path(args.eth_csv), npz)
    sol_splits = _load_asset_splits(Path(args.sol_csv), npz)

    # Precompute frozen BTC RL+LLM 5m weight trajectories for zero-shot macro transfer
    btc_rl_weights = {}
    for fam_name, _, _ in families:
        if fam_name == "buy_and_hold":
            continue
        for pol in ("A_base", "E_vol_gate", "VADER_grd_stress", "VADER_combo_vol",
                    "DS_PT_grd_stress", "DS_combo_grd_tb", "DS_WS_grd_s72h"):
            for sp in SPLITS:
                btc_rl_weights[(fam_name, pol, sp)] = _bt_to_5m_weights(
                    fam_bts[fam_name][pol][sp], len(npz[sp]["midpoint"]), base_cfg.step_gap, base_cfg.max_position
                )

    cross_rows, cross_boot_rows = [], []
    cls_by_asset = {}
    rl_bts_by_asset = {}  # (asset, fam, pol, sp) -> bt
    ov_bts_by_asset = {}  # (asset, pol, sp) -> bt
    bh_caps_btc = fam_caps["buy_and_hold"]

    for asset_name, a_splits in (("ETH", eth_splits), ("SOL", sol_splits)):
        print(f"  Zero-shot evaluating {asset_name}/USDT ...", flush=True)
        cls_a = _calibrate_classical_on_asset(a_splits, base_cfg)
        cls_by_asset[asset_name] = cls_a
        for pol, sp_dict in cls_a.items():
            for sp in ("val", "test", "stress_bear", "full_oos"):
                cross_rows.append({"asset": asset_name, "transfer_mode": "target_classical", "policy": pol, "split": sp, **sp_dict[sp][0]})

        # 3A: Pure BTC-calibrated Macro LLM Overlay applied zero-shot onto ETH / SOL Buy & Hold
        for pol in ("VADER_grd_stress", "DS_PT_grd_stress", "DS_WS_grd_s72h", "DS_combo_grd_tb"):
            sp_r = {}
            for sp in SPLITS:
                w = np.clip(bh_caps_btc[pol][sp].astype(np.float64) / 2.0, 0.0, 1.0)
                sp_r[sp] = e31.run_continuous_weights(a_splits[sp]["price"], a_splits[sp]["time_ns"], w, base_cfg)
            m_te, bt_te = sp_r["test"]
            m_be, bt_be = sp_r["stress_bear"]
            sp_r["full_oos"] = _combine_oos_bt(bt_te, bt_be, base_cfg.periods_per_year, m_te["avg_pos_pct"], m_be["avg_pos_pct"], m_te["num_trades"], m_be["num_trades"])
            for sp in ("val", "test", "stress_bear", "full_oos"):
                ov_bts_by_asset[(asset_name, pol, sp)] = sp_r[sp][1]
                cross_rows.append({"asset": asset_name, "transfer_mode": "macro_llm_overlay_on_bh", "policy": pol, "split": sp, **sp_r[sp][0]})

        for sp in ("test", "stress_bear", "full_oos"):
            for cand in ("DS_PT_grd_stress", "DS_combo_grd_tb", "DS_WS_grd_s72h"):
                rc = ov_bts_by_asset[(asset_name, cand, sp)]["returns"]
                bases = [("VADER_grd_stress", ov_bts_by_asset[(asset_name, "VADER_grd_stress", sp)]["returns"])] + [
                    (p, cls_a[p][sp][1]["returns"]) for p in ("Buy_and_Hold", "VolTarget_BH", "VolTarget_Cont", "TSMOM_EMA", "TrailingStop_BH", "E_vol_gate")
                ]
                for bname, rb in bases:
                    st = e31.block_bootstrap_pvalue(rc, rb, base_cfg.periods_per_year, n_boot=args.bootstrap_b, mean_block=24, seed=42)
                    cross_boot_rows.append({"asset": asset_name, "transfer_mode": "macro_llm_overlay_on_bh", "split": sp, "cand": cand, "base": bname, **st})

        # 3B: Zero-Shot Frozen BTC RL + LLM Timing Signal executed on ETH / SOL
        if not args.local_only:
            for fam_name in ("A_zscore", "A_vote"):
                for pol in ("A_base", "E_vol_gate", "VADER_grd_stress", "VADER_combo_vol",
                            "DS_PT_grd_stress", "DS_combo_grd_tb", "DS_WS_grd_s72h"):
                    sp_r = {}
                    for sp in SPLITS:
                        w = btc_rl_weights[(fam_name, pol, sp)]
                        sp_r[sp] = e31.run_continuous_weights(a_splits[sp]["price"], a_splits[sp]["time_ns"], w, base_cfg)
                    m_te, bt_te = sp_r["test"]
                    m_be, bt_be = sp_r["stress_bear"]
                    sp_r["full_oos"] = _combine_oos_bt(bt_te, bt_be, base_cfg.periods_per_year, m_te["avg_pos_pct"], m_be["avg_pos_pct"], m_te["num_trades"], m_be["num_trades"])
                    for sp in ("val", "test", "stress_bear", "full_oos"):
                        rl_bts_by_asset[(asset_name, fam_name, pol, sp)] = sp_r[sp][1]
                        cross_rows.append({"asset": asset_name, "transfer_mode": f"zero_shot_{fam_name}", "policy": pol, "split": sp, **sp_r[sp][0]})

                for sp in ("test", "stress_bear", "full_oos"):
                    for cand in ("DS_combo_grd_tb", "DS_PT_grd_stress"):
                        rc = rl_bts_by_asset[(asset_name, fam_name, cand, sp)]["returns"]
                        bases = [
                            ("VADER_combo_vol", rl_bts_by_asset[(asset_name, fam_name, "VADER_combo_vol", sp)]["returns"]),
                            ("VADER_grd_stress", rl_bts_by_asset[(asset_name, fam_name, "VADER_grd_stress", sp)]["returns"]),
                            ("E_vol_gate", rl_bts_by_asset[(asset_name, fam_name, "E_vol_gate", sp)]["returns"]),
                        ] + [(p, cls_a[p][sp][1]["returns"]) for p in ("Buy_and_Hold", "VolTarget_BH", "VolTarget_Cont", "TSMOM_EMA", "TrailingStop_BH")]
                        for bname, rb in bases:
                            st = e31.block_bootstrap_pvalue(rc, rb, base_cfg.periods_per_year, n_boot=args.bootstrap_b, mean_block=24, seed=42)
                            cross_boot_rows.append({"asset": asset_name, "transfer_mode": f"zero_shot_{fam_name}", "split": sp, "cand": cand, "base": bname, **st})

    # 3C: Equal-Weight 3-Asset Crypto Basket (1/3 BTC + 1/3 ETH + 1/3 SOL)
    print("  Evaluating Equal-Weight 3-Asset Crypto Basket (BTC + ETH + SOL) ...", flush=True)
    def _basket_metrics(rb, re, rs):
        n = min(len(rb), len(re), len(rs))
        r = (rb[:n] + re[:n] + rs[:n]) / 3.0
        eq = np.concatenate([[1.0], np.cumprod(1.0 + r)])
        bt = {"returns": r, "level": np.zeros(n, dtype=np.int8), "traded": np.zeros(n), "cost": np.zeros(n), "equity": eq}
        m = compute_metrics(bt, base_cfg.periods_per_year)
        m = e31._enrich_metrics(m, bt, base_cfg.periods_per_year, float("nan"))
        return m, bt

    basket_cls = {}
    for pol in ("Buy_and_Hold", "VolTarget_BH", "VolTarget_Cont", "TSMOM_EMA", "TrailingStop_BH"):
        basket_cls[pol] = {}
        for sp in ("test", "stress_bear", "full_oos"):
            rb = cls_fo_bts[pol]["returns"] if sp == "full_oos" else cls_bts[(pol, sp)]["returns"]
            re = cls_by_asset["ETH"][pol][sp][1]["returns"]
            rs = cls_by_asset["SOL"][pol][sp][1]["returns"]
            m, bt = _basket_metrics(rb, re, rs)
            basket_cls[pol][sp] = bt
            cross_rows.append({"asset": "BASKET_BTC_ETH_SOL", "transfer_mode": "equal_weight_classical", "policy": pol, "split": sp, **m})

    # Pure macro overlay on 3-asset basket (always available even in --local-only)
    basket_ov = {}
    for pol in ("VADER_grd_stress", "DS_PT_grd_stress", "DS_WS_grd_s72h", "DS_combo_grd_tb"):
        basket_ov[pol] = {}
        for sp in ("test", "stress_bear", "full_oos"):
            rb = fam_bts["buy_and_hold"][pol][sp]["returns"]
            re = ov_bts_by_asset[("ETH", pol, sp)]["returns"]
            rs = ov_bts_by_asset[("SOL", pol, sp)]["returns"]
            m, bt = _basket_metrics(rb, re, rs)
            basket_ov[pol][sp] = bt
            cross_rows.append({"asset": "BASKET_BTC_ETH_SOL", "transfer_mode": "macro_llm_overlay_on_bh", "policy": pol, "split": sp, **m})

    if not args.local_only:
        for fam_name in ("A_zscore", "A_vote"):
            b_rl = {}
            for pol in ("A_base", "E_vol_gate", "VADER_grd_stress", "VADER_combo_vol", "DS_PT_grd_stress", "DS_combo_grd_tb", "DS_WS_grd_s72h"):
                b_rl[pol] = {}
                for sp in ("test", "stress_bear", "full_oos"):
                    rb = fam_bts[fam_name][pol][sp]["returns"]
                    re = rl_bts_by_asset[("ETH", fam_name, pol, sp)]["returns"]
                    rs = rl_bts_by_asset[("SOL", fam_name, pol, sp)]["returns"]
                    m, bt = _basket_metrics(rb, re, rs)
                    b_rl[pol][sp] = bt
                    cross_rows.append({"asset": "BASKET_BTC_ETH_SOL", "transfer_mode": f"zero_shot_{fam_name}", "policy": pol, "split": sp, **m})
            for sp in ("test", "stress_bear", "full_oos"):
                for cand in ("DS_combo_grd_tb", "DS_PT_grd_stress"):
                    rc = b_rl[cand][sp]["returns"]
                    bases = [
                        ("VADER_combo_vol", b_rl["VADER_combo_vol"][sp]["returns"]),
                        ("VADER_grd_stress", b_rl["VADER_grd_stress"][sp]["returns"]),
                        ("E_vol_gate", b_rl["E_vol_gate"][sp]["returns"]),
                    ] + [(p, basket_cls[p][sp]["returns"]) for p in ("Buy_and_Hold", "VolTarget_BH", "VolTarget_Cont", "TSMOM_EMA", "TrailingStop_BH")]
                    for bname, rb in bases:
                        st = e31.block_bootstrap_pvalue(rc, rb, base_cfg.periods_per_year, n_boot=args.bootstrap_b, mean_block=24, seed=42)
                        cross_boot_rows.append({"asset": "BASKET_BTC_ETH_SOL", "transfer_mode": f"zero_shot_{fam_name}", "split": sp, "cand": cand, "base": bname, **st})

    df_cross = pd.DataFrame(cross_rows)
    df_cross.to_csv(out_root / "cross_asset_summary.csv", index=False)
    df_cb = pd.DataFrame(cross_boot_rows)
    df_cb.to_csv(out_root / "cross_asset_bootstrap.csv", index=False)

    # Console summary tables
    pd.set_option("display.max_rows", 500)
    pd.set_option("display.width", 180)
    mcols = ["sharpe", "sortino", "romad", "cum_return_pct", "max_drawdown_pct", "cvar95_pct", "num_trades", "avg_pos_pct"]

    print("\n=== MODULE 1: BTC FULL 11.1-MONTH UNSEEN OOS (Jul 2025 -> Jun 2026) ===")
    print(df_fo[["family", "policy"] + mcols].round(3).to_string(index=False))

    print("\n=== MODULE 1 BOOTSTRAP: BTC FULL_OOS (B=2000, 24h BLOCKS) ===")
    print(df_bfo.round(4).to_string(index=False))

    print("\n=== MODULE 2: BTC TRANSACTION-COST SENSITIVITY (FULL_OOS, 0.04% .. 0.60% RT) ===")
    keep_p = ["Buy_and_Hold", "VolTarget_BH", "TrailingStop_BH", "Stage1_GRU_Rule", "E_vol_gate", "VADER_combo_vol", "DS_PT_grd_stress", "DS_combo_grd_tb"]
    sub_c = df_cost[(df_cost["split"] == "full_oos") & (df_cost["policy"].isin(keep_p))]
    print(sub_c[["rt_cost_pct", "family", "policy", "sharpe", "cum_return_pct", "max_drawdown_pct", "num_trades"]].round(3).to_string(index=False))

    print("\n=== MODULE 3: ZERO-SHOT CROSS-ASSET TRANSFER (ETH, SOL, BASKET) ===")
    sub_x = df_cross[df_cross["split"].isin(["test", "stress_bear", "full_oos"])]
    print(sub_x[["asset", "transfer_mode", "split", "policy", "sharpe", "cum_return_pct", "max_drawdown_pct", "cvar95_pct"]].round(3).to_string(index=False))

    print("\n=== MODULE 3 BOOTSTRAP (FULL_OOS & STRESS_BEAR) ===")
    sub_xb = df_cb[df_cb["split"].isin(["stress_bear", "full_oos"])]
    print(sub_xb.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
