"""E28: Fresh 4-Hour LLM Sentiment & Tail-Risk Ablation (A/B/C/D + Risk Overlays E/F) + Seed Ensemble.

Built on the locked E25/E27 winner: multi-regime 5m data (2020-2025 train), 12-target 8-dim OOF GRU,
DDQN (128x128), 1-hour Long-or-Cash graded sizing (0%/50%/100%), drawdown_penalized (lam=0.5).

Part I — Zero-Retraining Seed Ensemble & Risk-Overlay Gate (using E25/E26 frozen 1h_dd checkpoints):
  - A_ens    : Mean Q-value ensemble over all E25/E26 seeds passing validation (val Sharpe > B&H).
  - E_vol    : Market-volatility risk overlay on A_ens (cap exposure when 24h realized vol > threshold).
  - F_llm    : Fresh 4h LLM tail-risk overlay on A_ens (cap exposure when tail_risk_4h > threshold).
  - A_scaled : Exposure-matched constant scaling of A_ens matching F_llm's val exposure.
  Thresholds/caps are selected strictly on `val` (from train-period quantiles) and evaluated once
  on `test` and `stress_bear`.

Part II — End-to-End 5-Seed Fresh 4-Hour LLM RL Ablation (directly answers RQ1 and RQ3):
  - A : Market only (reuses E25/E26 5 seeds)
  - B : Market + fresh 4h sentiment (sent_4h, ext_sent_4h, has_tweets_4h)     -> RQ1: B - A
  - C : Market + fresh 4h risk      (risk_4h, tail_risk_4h, has_tweets_4h)    -> isolates risk
  - D : Market + both               (sent_4h, ext_sent_4h, risk_4h, tail_risk_4h, has_tweets_4h) -> RQ3: D - B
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
from rltrade.env import EnvConfig, Market, TradingEnv, run_policy
from rltrade.metrics import compute_metrics
from rltrade.runner import RunSpec, backtest_saved, load_saved, run

DDQN_HP = dict(
    lr=7.876458856710097e-05,
    gamma=0.99,
    net_dims=(128, 128),
    batch_size=256,
    target_update=500,
    eps_fraction=0.25,
    replay_ratio=0.25,
)

ARMS = {
    "A": (),
    "B": ("sent_4h", "ext_sent_4h", "has_tweets_4h"),
    "C": ("risk_4h", "tail_risk_4h", "has_tweets_4h"),
    "D": ("sent_4h", "ext_sent_4h", "risk_4h", "tail_risk_4h", "has_tweets_4h"),
}


@th.no_grad()
def run_gated_ensemble(agents, market, cfg, gate_signal=None, threshold=None, cap_level=0):
    """Run mean-Q ensemble of `agents` on `market`, optionally capping level <= cap_level when gate_signal > threshold."""
    env = TradingEnv(market, cfg, num_envs=1, mode="eval", seed=0)
    obs = env.reset()
    T = env.ep_steps
    rec = {k: np.empty(T) for k in ("eq_prev", "eq_next", "level", "traded", "cost")}
    bar = np.empty(T, dtype=np.int64)
    for t in range(T):
        idx = int(env.idx[0])
        bar[t] = idx
        q_mean = sum(ag.q(obs.to(ag.device)).to(market.device) for ag in agents) / len(agents)
        action = q_mean.argmax(-1)
        if gate_signal is not None and threshold is not None and gate_signal[idx] > threshold:
            cur_lvl = int(env.level[0])
            if cur_lvl > cap_level:
                action = th.zeros_like(action)       # step down toward cap_level
            elif cur_lvl == cap_level and int(action[0]) == 2:
                action = th.ones_like(action)        # block growing above cap_level
        obs, _, _, info = env.step(action)
        for k in rec:
            rec[k][t] = float(info[k][0])
    eq_prev_safe = np.maximum(rec["eq_prev"], 1e-12)
    ret = np.where(rec["eq_prev"] > 0, rec["eq_next"] / eq_prev_safe - 1.0, 0.0)
    bt = {
        "returns": ret,
        "level": rec["level"].astype(np.int8),
        "traded": rec["traded"] / eq_prev_safe,
        "cost": rec["cost"] / eq_prev_safe,
        "time_ns": market.time_ns[bar],
        "equity": np.concatenate([[1.0], np.cumprod(1.0 + ret)]),
    }
    return compute_metrics(bt, cfg.periods_per_year), bt


def run_part1_ensemble_and_overlays(e25_root: Path, prep_dir: Path, gru_dir: Path, out_root: Path, dev, bh_val_sharpe: float):
    """Part I: Zero-retraining seed ensemble (A_ens) + market-vol (E) vs 4h LLM tail-risk (F) overlays."""
    base_cfg = EnvConfig(
        state="A", factor_dim=8, bar_minutes=5, step_gap=12,
        allow_short=False, max_position=2, holding_norm_bars=288,
        reward="drawdown_penalized", reward_scale=100.0, reward_kwargs={"lam": 0.5},
    )
    agents, kept_seeds = [], []
    for s in range(5):
        rdir = e25_root / "rl" / "models" / "e25_1h_dd" / f"ddqn_A_drawdown_penalized_long_cash_g2_s{s}"
        if not (rdir / "metrics.json").exists():
            continue
        row = json.loads((rdir / "metrics.json").read_text())["row"]
        if float(row["val_sharpe"]) > bh_val_sharpe:
            _, ag, _, _, _ = load_saved(rdir, device=str(dev), use_fallback=False)
            ag.q.eval()
            agents.append(ag)
            kept_seeds.append(s)

    if not agents:
        print("[Part I] No validation-passing E25 seeds found; skipping ensemble & risk overlays.")
        return pd.DataFrame()

    print(f"\n=== PART I: Seed Ensemble (seeds {kept_seeds}) & Risk Overlays (E vs F) ===")
    splits = ("val", "test", "stress_bear")
    markets = {sp: Market(prep_dir, gru_dir, sp, base_cfg, dev) for sp in splits}
    npz = {sp: np.load(prep_dir / f"market_{sp}.npz") for sp in ("train",) + splits}

    # Baseline A_ens
    part1_rows = []
    ens_val_m, _ = run_gated_ensemble(agents, markets["val"], base_cfg)
    for sp in splits:
        m, _ = run_gated_ensemble(agents, markets[sp], base_cfg)
        part1_rows.append({"policy": f"A_ens (s{','.join(map(str, kept_seeds))})", "split": sp, **m})

    # Fit candidate quantile thresholds strictly on the same TRAIN window (2024-01 -> 2025-01, active tweet bars)
    tr_has_tw = npz["train"]["has_tweets_4h"] > 0.5
    tr_vol = npz["train"]["vol_24h"][tr_has_tw]
    tr_tail = npz["train"]["tail_risk_4h"][tr_has_tw]
    qs = (0.75, 0.80, 0.85, 0.90, 0.95)

    def select_overlay(name, sig_key, tr_dist):
        best = None
        for q in qs:
            thr = float(np.quantile(tr_dist, q))
            for cap in (0, 1):
                m_val, _ = run_gated_ensemble(agents, markets["val"], base_cfg,
                                              gate_signal=npz["val"][sig_key], threshold=thr, cap_level=cap)
                # Selection strictly on val: maximize Sharpe (prefer lower MDD on tie)
                score = (m_val["sharpe"], -m_val["max_drawdown_pct"])
                if best is None or score > best[0]:
                    best = (score, q, thr, cap, m_val)
        _, best_q, best_thr, best_cap, _ = best
        print(f"  [{name}] val-selected q={best_q:.2f} (thr={best_thr:.5f}, cap_level={best_cap} [{50*best_cap}%])")
        for sp in splits:
            m, _ = run_gated_ensemble(agents, markets[sp], base_cfg,
                                      gate_signal=npz[sp][sig_key], threshold=best_thr, cap_level=best_cap)
            part1_rows.append({"policy": f"{name} (q={best_q:.2f},cap={50*best_cap}%)", "split": sp, **m})
        return best_q, best_thr, best_cap, best[4]

    select_overlay("E_vol_gate", "vol_24h", tr_vol)
    _, _, _, f_val_m = select_overlay("F_llm_risk_gate", "tail_risk_4h", tr_tail)

    # Exposure-matched constant scaling control (matches F's val exposure relative to A_ens)
    scale_ratio = min(1.0, max(0.05, f_val_m["exposure_pct"] / max(ens_val_m["exposure_pct"], 1e-6)))
    scaled_cfg = EnvConfig(**{**base_cfg.__dict__, "position_frac": scale_ratio})
    for sp in splits:
        m, _ = run_gated_ensemble(agents, markets[sp], scaled_cfg)
        part1_rows.append({"policy": f"A_ens_scaled ({100*scale_ratio:.0f}%)", "split": sp, **m})

    df1 = pd.DataFrame(part1_rows)[["split", "policy", "sharpe", "cum_return_pct", "max_drawdown_pct", "num_trades", "exposure_pct"]]
    df1.to_csv(out_root / "e28_part1_ensemble_overlays.csv", index=False)
    print(df1.round(3).to_string(index=False))
    return df1


def main():
    ap = argparse.ArgumentParser(description="E28: Fresh 4h LLM ablation (A/B/C/D) + Seed Ensemble & Risk Overlays (E/F)")
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--e25-dir", required=True, help="Existing e25_runs dir containing dim=8 OOF GRU and Arm A seeds")
    ap.add_argument("--gru-dir", default="", help="Optional explicit GRU dir override")
    ap.add_argument("--arms", nargs="+", default=["A", "B", "C", "D"], choices=["A", "B", "C", "D"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--rl-steps", type=int, default=500_000)
    ap.add_argument("--eval-every", type=int, default=100_000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    prep_dir = Path(args.prepared)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    e25_root = Path(args.e25_dir)
    gru_dir = Path(args.gru_dir) if args.gru_dir else (e25_root / "gru_5m_dim8_oof_s0")
    if not (gru_dir / "metrics.json").exists():
        raise FileNotFoundError(f"Expected cached dim=8 OOF GRU at {gru_dir}")
    gru_m = json.loads((gru_dir / "metrics.json").read_text())
    start_skip = int(gru_m.get("oof_valid_start", 288))
    dev = seeding.pick_device(args.device)

    # Confirm 4h tweet signals exist in prepared market files
    sample_m = np.load(prep_dir / "market_val.npz")
    for req in ("sent_4h", "ext_sent_4h", "risk_4h", "tail_risk_4h", "has_tweets_4h", "vol_24h"):
        if req not in sample_m.files:
            raise KeyError(f"Missing {req!r} in {prep_dir}/market_val.npz — rebuild with prepare_multiregime_5m.py --tweets-4h")

    # Buy & Hold 1h reference across val, test, stress_bear
    bh_cfg = EnvConfig(state="A", factor_dim=8, bar_minutes=5, step_gap=12, allow_short=False, max_position=2)
    bh_row = run(RunSpec("e28_baselines", "buy_and_hold", env=bh_cfg, tag="1h"),
                 prep_dir, gru_dir, out_root / "rl", device=args.device, eval_splits=("val", "test", "stress_bear"))
    bh_val_sharpe = float(bh_row["val_sharpe"])

    # Part I: Zero-retraining seed ensemble + overlays (E vs F)
    run_part1_ensemble_and_overlays(e25_root, prep_dir, gru_dir, out_root, dev, bh_val_sharpe)

    # Part II: End-to-end 5-seed fresh 4h LLM RL ablation (A/B/C/D)
    print("\n=== PART II: End-to-End Fresh 4h LLM Ablation (A / B / C / D) ===")
    seeds = [0] if args.smoke else args.seeds
    hp = dict(DDQN_HP)
    if args.smoke:
        hp.update(learning_starts=256, buffer_size=4096, batch_size=64, num_envs=4)

    ablation_rows = []
    for arm in args.arms:
        sigs = ARMS[arm]
        for s in seeds:
            # Reuse E25/E26 Arm A checkpoints when present
            e25_rdir = e25_root / "rl" / "models" / "e25_1h_dd" / f"ddqn_A_drawdown_penalized_long_cash_g2_s{s}"
            if arm == "A" and not args.smoke and (e25_rdir / "metrics.json").exists():
                mets, _ = backtest_saved(e25_rdir, ("val", "test", "stress_bear"),
                                         prepared_dir=prep_dir, factor_dir=gru_dir, device=args.device, use_fallback=False)
                val_pass = mets["val"]["sharpe"] > bh_val_sharpe
                print(f"[reuse E25] Arm A s{s} | val {mets['val']['sharpe']:+.3f} | test {mets['test']['sharpe']:+.3f} | bear {mets['stress_bear']['sharpe']:+.3f}")
            else:
                env_cfg = EnvConfig(
                    state="A",
                    signals=sigs,
                    factor_dim=8,
                    bar_minutes=5,
                    step_gap=12,
                    episode_bars=2016,
                    start_skip=start_skip,
                    allow_short=False,
                    max_position=2,
                    holding_norm_bars=288,
                    reward="drawdown_penalized",
                    reward_scale=100.0,
                    reward_kwargs={"lam": 0.5},
                )
                spec = RunSpec(
                    experiment=f"e28_arm_{arm}",
                    agent="ddqn",
                    seed=s,
                    env=env_cfg,
                    agent_hp=hp,
                    total_steps=1024 if args.smoke else args.rl_steps,
                    eval_every=512 if args.smoke else args.eval_every,
                    val_chunks=1,
                    min_val_trades=5,
                    tag=f"4h_{arm}",
                )
                # Train & select strictly on `val`; then evaluate frozen checkpoint once on val/test/stress_bear
                run(spec, prep_dir, gru_dir, out_root / "rl", device=args.device, eval_splits=("val",))
                rdir = out_root / "rl" / "models" / spec.run_id
                mets, _ = backtest_saved(rdir, ("val", "test", "stress_bear"),
                                         prepared_dir=prep_dir, factor_dir=gru_dir, device=args.device, use_fallback=False)
                val_pass = mets["val"]["sharpe"] > bh_val_sharpe

            for sp in ("val", "test", "stress_bear"):
                m = mets[sp]
                ablation_rows.append({
                    "arm": arm, "seed": s, "split": sp, "val_pass": val_pass,
                    "sharpe": m["sharpe"], "cum_return_pct": m["cum_return_pct"],
                    "max_drawdown_pct": m["max_drawdown_pct"], "num_trades": m["num_trades"],
                    "exposure_pct": m["exposure_pct"],
                    # Val-fallback adjusted metrics (if seed fails val, trades as cash = 0)
                    "fb_sharpe": m["sharpe"] if val_pass else 0.0,
                    "fb_return_pct": m["cum_return_pct"] if val_pass else 0.0,
                    "fb_mdd_pct": m["max_drawdown_pct"] if val_pass else 0.0,
                })

    df2 = pd.DataFrame(ablation_rows)
    df2.to_csv(out_root / "e28_part2_ablation_per_seed.csv", index=False)

    print("\n=== PART II SUMMARY (RAW 5-SEED MEAN +/- STD) ===")
    print(df2.groupby(["split", "arm"])[["sharpe", "cum_return_pct", "max_drawdown_pct", "num_trades", "exposure_pct"]].agg(["mean", "std"]).round(4))
    print("\n=== PART II SUMMARY (WITH VAL STAY-FLAT FALLBACK) ===")
    print(df2.groupby(["split", "arm"])[["fb_sharpe", "fb_return_pct", "fb_mdd_pct", "val_pass"]].mean().round(4))

    # Paired contrasts (B - A for RQ1, D - B for RQ3, D - A overall)
    contrasts = []
    for sp in ("val", "test", "stress_bear"):
        sub = df2[df2["split"] == sp].pivot(index="seed", columns="arm", values=["sharpe", "cum_return_pct", "max_drawdown_pct"])
        for a2, a1, rq in (("B", "A", "RQ1: B-A (sentiment)"), ("D", "B", "RQ3: D-B (risk on top of sent)"), ("D", "A", "D-A (both vs market)")):
            if a2 in sub["sharpe"].columns and a1 in sub["sharpe"].columns:
                ds = (sub["sharpe"][a2] - sub["sharpe"][a1]).dropna()
                dr = (sub["cum_return_pct"][a2] - sub["cum_return_pct"][a1]).dropna()
                dm = (sub["max_drawdown_pct"][a2] - sub["max_drawdown_pct"][a1]).dropna()
                contrasts.append({
                    "split": sp, "contrast": rq, "n": len(ds),
                    "d_sharpe_mean": ds.mean(), "d_sharpe_std": ds.std(ddof=1) if len(ds) > 1 else np.nan,
                    "d_ret_mean": dr.mean(), "d_mdd_mean": dm.mean(),
                })
    cdf = pd.DataFrame(contrasts)
    cdf.to_csv(out_root / "e28_contrasts.csv", index=False)
    print("\n=== PAIRED CONTRASTS (NEGATIVE d_mdd = LOWER DRAWDOWN) ===")
    print(cdf.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
