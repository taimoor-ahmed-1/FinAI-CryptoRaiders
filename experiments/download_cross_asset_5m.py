"""Download 5-minute spot klines from Binance Vision for cross-asset evaluation (ETHUSDT, SOLUSDT).

Saves compact gzipped CSVs (`timestamp,open,high,low,close,volume`) aligned to 2024-01-01 .. 2026-06-06 UTC.
"""
import argparse
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

BASE_MONTHLY = "https://data.binance.vision/data/spot/monthly/klines/{sym}/5m/{sym}-5m-{ym}.zip"
BASE_DAILY = "https://data.binance.vision/data/spot/daily/klines/{sym}/5m/{sym}-5m-{ymd}.zip"


def _parse_kline_csv(raw_bytes: bytes) -> pd.DataFrame:
    df = pd.read_csv(
        io.BytesIO(raw_bytes),
        header=None,
        usecols=[0, 1, 2, 3, 4, 5],
        names=["open_time", "open", "high", "low", "close", "volume"],
    )
    # Binance switched from ms to us timestamps in Jan 2025 on some spot archives
    ot = pd.to_numeric(df["open_time"], errors="coerce")
    # Convert > 1e14 (microseconds) to milliseconds
    ms = ot.where(ot < 1e14, ot // 1000)
    df["timestamp"] = pd.to_datetime(ms, unit="ms", utc=True)
    return df[["timestamp", "open", "high", "low", "close", "volume"]]


def _fetch_month(sym: str, ym: str) -> pd.DataFrame | None:
    url = BASE_MONTHLY.format(sym=sym, ym=ym)
    for _ in range(3):
        try:
            r = requests.get(url, timeout=20)
            if r.status_code == 200:
                with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                    name = zf.namelist()[0]
                    return _parse_kline_csv(zf.read(name))
            if r.status_code == 404:
                return None
        except Exception:
            continue
    return None


def download_symbol(sym: str, out_path: Path, start_ym: str = "2024-01", end_date: str = "2026-06-06") -> Path:
    if out_path.exists():
        print(f"  [cache] {sym} already exists: {out_path}")
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    months = pd.period_range(start_ym, end_date[:7], freq="M").strftime("%Y-%m").tolist()
    dfs = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(_fetch_month, sym, ym): ym for ym in months}
        for fut in as_completed(futs):
            ym = futs[fut]
            df = fut.result()
            if df is not None:
                dfs.append(df)
            else:
                print(f"  [warn] {sym} missing month {ym}")
    full = pd.concat(dfs, ignore_index=True)
    full = full.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
    full = full[(full["timestamp"] >= f"{start_ym}-01 00:00:00+00:00") & (full["timestamp"] <= f"{end_date} 23:55:00+00:00")]
    full.to_csv(out_path, index=False, compression="gzip")
    print(f"  [ok] {sym}: {len(full):,} rows ({full['timestamp'].iloc[0]} -> {full['timestamp'].iloc[-1]}) -> {out_path}")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", default=["ETHUSDT", "SOLUSDT"])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--start-ym", default="2024-01")
    ap.add_argument("--end-date", default="2026-06-06")
    args = ap.parse_args()
    for sym in args.symbols:
        short = sym.replace("USDT", "")
        download_symbol(sym, args.out_dir / f"{short}_5m_{args.start_ym}-01_{args.end_date}.csv.gz", args.start_ym, args.end_date)


if __name__ == "__main__":
    main()
