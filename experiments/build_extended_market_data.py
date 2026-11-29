"""
Extended Binance BTC + ETH + Derivatives Market Data Builder (2020-01-01 .. 2026-06-06)

Downloads (resumable, SHA-256 verified against Binance .CHECKSUM):
  - BTCUSDT spot 1m monthly klines  (2020-01 .. 2026-06) -> market_data/raw/btc_klines_1m/
  - ETHUSDT spot 1m monthly klines  (2020-01 .. 2026-06) -> market_data/raw/eth_klines_1m/
  - BTCUSDT futures fundingRate     (2020-01 .. 2026-06) -> market_data/raw/funding_rate/
  - BTCUSDT futures daily metrics   (2021-12-01 .. 2026-06-06) -> market_data/raw/futures_metrics/

Assembles a clean, causal 5-minute bar dataset (from the 1m klines so intra-bar 1m realized
volatility and real next-bar open execution prices are preserved):
  -> market_data/BTC_5m_2020-01-01_2026-06-06.parquet (and .csv with --csv)
"""
import argparse
import hashlib
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE = "https://data.binance.vision/data"
START, END = date(2020, 1, 1), date(2026, 6, 6)
METRICS_START = date(2021, 12, 1)

RAW = Path("market_data/raw")
DIRS = {
    "btc_1m": RAW / "btc_klines_1m",
    "eth_1m": RAW / "eth_klines_1m",
    "funding": RAW / "funding_rate",
    "metrics": RAW / "futures_metrics",
}
OUT_CSV_GZ = Path("market_data/BTC_5m_2020-01-01_2026-06-06.csv.gz")
TIMEOUT, WORKERS = 120, 10


def months(a=START, b=END):
    y, m = a.year, a.month
    while (y, m) <= (b.year, b.month):
        yield f"{y}-{m:02d}"
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def days(a=METRICS_START, b=END):
    d = a
    while d <= b:
        yield d
        d += timedelta(days=1)


def build_jobs():
    jobs = []
    for ym in months():
        jobs.append((f"{BASE}/spot/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-{ym}.zip", DIRS["btc_1m"] / f"{ym}.zip"))
        jobs.append((f"{BASE}/spot/monthly/klines/ETHUSDT/1m/ETHUSDT-1m-{ym}.zip", DIRS["eth_1m"] / f"{ym}.zip"))
        jobs.append((f"{BASE}/futures/um/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-{ym}.zip", DIRS["funding"] / f"{ym}.zip"))
    for d in days():
        ds = d.isoformat()
        jobs.append((f"{BASE}/futures/um/daily/metrics/BTCUSDT/BTCUSDT-metrics-{ds}.zip", DIRS["metrics"] / f"{ds}.zip"))
    return jobs


def fetch(url: str, dest: Path) -> str:
    if dest.exists() and dest.stat().st_size > 0:
        return "skip"
    try:
        r = requests.get(url, timeout=TIMEOUT)
        if r.status_code == 404:
            return "404"
        r.raise_for_status()
        c = requests.get(url + ".CHECKSUM", timeout=TIMEOUT)
        if c.status_code == 200:
            want = c.text.split()[0].strip().lower()
            if hashlib.sha256(r.content).hexdigest() != want:
                return "err:checksum mismatch"
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".zip.part")
        tmp.write_bytes(r.content)
        tmp.replace(dest)
        return "ok"
    except Exception as e:
        return f"err:{str(e)[:60]}"


def download():
    js = build_jobs()
    counts = {"ok": 0, "skip": 0, "404": 0, "err": 0}
    print(f"Checking/downloading {len(js)} archives into {RAW.resolve()} ...")
    with ThreadPoolExecutor(WORKERS) as pool:
        futs = {pool.submit(fetch, u, p): u for u, p in js}
        for n, f in enumerate(as_completed(futs), 1):
            res = f.result()
            counts[res if res in counts else "err"] += 1
            if res not in ("ok", "skip"):
                print(f"  [{res}] {futs[f].rsplit('/', 1)[-1]}")
            if n % 250 == 0 or n == len(js):
                mb = sum(p.stat().st_size for d in DIRS.values() if d.exists() for p in d.glob("*.zip")) / 1e6
                print(f"  {n}/{len(js)} {counts} ({mb:.1f} MB total on disk)")
    print("download complete:", counts)


def _read_zip_csv(path: Path, header=None) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        raw = z.read(z.namelist()[0])
    first = raw.split(b"\n", 1)[0]
    has_header = not first[:1].isdigit()
    df = pd.read_csv(io.BytesIO(raw), header=0 if has_header else None)
    if not has_header and header is not None:
        df.columns = header[:df.shape[1]]
    return df


def _to_utc(v) -> pd.Series:
    v = pd.to_numeric(v, errors="coerce")
    unit = np.where(v > 1e14, "us", "ms")
    out = pd.Series(pd.NaT, index=v.index, dtype="datetime64[ns, UTC]")
    for u in ("us", "ms"):
        m = unit == u
        if m.any():
            out[m] = pd.to_datetime(v[m].astype("int64"), unit=u, utc=True)
    return out


def _load_klines_1m(directory: Path, prefix: str) -> pd.DataFrame:
    kh = ["open_time", "open", "high", "low", "close", "volume", "close_time",
          "quote_volume", "count", "taker_buy_base", "taker_buy_quote", "ignore"]
    parts = []
    for p in sorted(directory.glob("*.zip")):
        df = _read_zip_csv(p, kh)
        df["t"] = _to_utc(df["open_time"])
        parts.append(df[["t", "open", "high", "low", "close", "volume", "quote_volume", "count", "taker_buy_base"]])
    full = pd.concat(parts, ignore_index=True).drop_duplicates("t").sort_values("t").set_index("t")
    for c in full.columns:
        full[c] = pd.to_numeric(full[c], errors="coerce")
    # 1-minute log return for 5-min realized volatility
    full["ret_1m"] = np.log(full["close"]).diff()
    return full


def assemble(write_csv=False):
    t0 = pd.Timestamp(START, tz="UTC")
    t1 = pd.Timestamp(END, tz="UTC") + pd.Timedelta("1D") - pd.Timedelta("5min")
    grid_5m = pd.date_range(t0, t1, freq="5min", name="bar_start")

    print("Loading BTC 1m klines ...")
    btc1 = _load_klines_1m(DIRS["btc_1m"], "btc")
    btc1 = btc1.loc[t0: t1 + pd.Timedelta("4min")]

    print("Resampling BTC 1m -> 5m with intra-bar realized volatility ...")
    r = btc1.resample("5min", label="left", closed="left")
    out = pd.DataFrame(index=grid_5m)
    out["open"] = r["open"].first().reindex(grid_5m)
    out["high"] = r["high"].max().reindex(grid_5m)
    out["low"] = r["low"].min().reindex(grid_5m)
    out["close"] = r["close"].last().reindex(grid_5m)
    out["volume"] = r["volume"].sum().reindex(grid_5m)
    out["quote_volume"] = r["quote_volume"].sum().reindex(grid_5m)
    out["trades"] = r["count"].sum().reindex(grid_5m)
    out["taker_buy_base"] = r["taker_buy_base"].sum().reindex(grid_5m)
    out["vwap"] = np.where(out["volume"] > 0, out["quote_volume"] / out["volume"], out["close"])
    out["taker_flow_imb"] = np.where(out["volume"] > 0, 2.0 * out["taker_buy_base"] / out["volume"] - 1.0, 0.0)
    out["rv_1m_5m"] = r["ret_1m"].apply(lambda s: float(np.sqrt(np.nansum(s.to_numpy() ** 2)))).reindex(grid_5m)
    out["n_1m_bars"] = r["close"].count().reindex(grid_5m)
    out["next_open"] = out["open"].shift(-1)

    print("Loading ETH 1m klines -> 5m ...")
    eth1 = _load_klines_1m(DIRS["eth_1m"], "eth")
    eth1 = eth1.loc[t0: t1 + pd.Timedelta("4min")]
    er = eth1.resample("5min", label="left", closed="left")
    out["eth_close"] = er["close"].last().reindex(grid_5m)
    out["eth_volume"] = er["volume"].sum().reindex(grid_5m)
    out["eth_taker_buy"] = er["taker_buy_base"].sum().reindex(grid_5m)

    print("Loading funding rate ...")
    fund = pd.concat([_read_zip_csv(p, None) for p in sorted(DIRS["funding"].glob("*.zip"))], ignore_index=True)
    fund["t"] = _to_utc(fund["calc_time"])
    fund = fund.drop_duplicates("t").sort_values("t").set_index("t")
    out["funding_rate"] = pd.to_numeric(fund["last_funding_rate"], errors="coerce").reindex(grid_5m, method="ffill", limit=288)

    print("Loading futures metrics (2021-12 onward) ...")
    met = pd.concat([_read_zip_csv(p, None) for p in sorted(DIRS["metrics"].glob("*.zip"))], ignore_index=True)
    met["t"] = pd.to_datetime(met["create_time"], utc=True)
    met = met.drop_duplicates("t").sort_values("t").set_index("t")
    cols = {
        "sum_open_interest": "oi_btc",
        "sum_open_interest_value": "oi_usd",
        "count_toptrader_long_short_ratio": "top_ls_accounts",
        "sum_toptrader_long_short_ratio": "top_ls_positions",
        "count_long_short_ratio": "global_ls_accounts",
        "sum_taker_long_short_vol_ratio": "taker_ls_vol_ratio",
    }
    met = met[list(cols)].rename(columns=cols).apply(pd.to_numeric, errors="coerce")
    # Causal: metrics snapshot at time s is available on bars with bar_start >= s, max 1-day carry
    out = out.join(met.reindex(grid_5m, method="ffill", limit=288))

    out.to_csv(OUT_CSV_GZ, compression="gzip")
    print(f"Wrote {OUT_CSV_GZ} ({len(out):,} rows x {out.shape[1]} cols, {OUT_CSV_GZ.stat().st_size / 1e6:.1f} MB)")
    if write_csv:
        csv_p = OUT_CSV_GZ.with_suffix("")
        out.to_csv(csv_p)
        print(f"Wrote {csv_p} ({csv_p.stat().st_size / 1e6:.1f} MB)")

    # Integrity summary
    missing_btc = int(out["close"].isna().sum())
    print(f"Range: {out.index[0]} -> {out.index[-1]} | missing BTC 5m bars: {missing_btc}")
    for c in ["close", "eth_close", "funding_rate", "oi_btc"]:
        print(f"  {c:15s}: non-null={int(out[c].notna().sum()):,}/{len(out):,} ({100*out[c].notna().mean():.2f}%)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--csv", action="store_true")
    args = ap.parse_args()
    if args.download:
        download()
    if args.assemble:
        assemble(write_csv=args.csv)
