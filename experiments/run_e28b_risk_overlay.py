"""E28b: Zero-Retraining Risk-Overlay Evaluation of Denoised v2 LLM Signals.

Evaluates our forensic-audit mitigations (spam filtering, log1p(engagement) weighting,
and causal 24h/72h EMA smoothing) strictly on frozen E25/E26 `1h_dd` checkpoints
(NO RL retraining; runs in <1 minute on CPU via vectorized parallel grid evaluation).

Fixes two Part I artifacts from E28:
  1. Ensemble collapse: replaces raw unnormalized Q-averaging with scale-invariant
     `A_zscore` (per-step z-scored Q averaging) and `A_vote` (majority action vote),
     AND evaluates each individual validation-passing seed (`s0..s3`) directly for
     paired 4-seed mean +/- std statistics.
  2. Exposure-matched control: matches true mean capital deployed
     `avg_pos_pct = 100 * mean(level / max_position * position_frac)` on `val`
     (instead of `% bars with level > 0`).

Also evaluates a deterministic `buy_and_hold` overlay baseline (zero RL variance)
to isolate the pure risk-timing value of `F_llm_v2` vs `F_llm_v1_raw` vs `E_vol`
vs exposure-matched constant scaling.

Zero leakage:
  - All quantile thresholds are computed on `train` (2024-01 -> 2025-01 active tweet window).
  - `(q, cap_level)` is selected strictly on `val` (maximize Sharpe, tie-break lower MDD).
  - Held-out `test` and `stress_bear` are evaluated once with frozen thresholds.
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
from rltrade.env import EnvConfig, Market, TradingEnv
from rltrade.metrics import compute_metrics
from rltrade.runner import load_saved

SPLITS = ("val", "test", "stress_bear")
QS = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95)


@th.no_grad()
def _ensemble_action(agents, obs, mode: str, device) -> th.Tensor:
    if mode == "buy_and_hold":
        return th.full((obs.shape[0],), 2, dtype=th.long, device=device)
    if len(agents) == 1:
        ag = agents[0]
        return ag.q(obs.to(ag.device)).argmax(-1).to(device)
    if mode == "zscore":
        qs = []
        for ag in agents:
            q = ag.q(obs.to(ag.device)).to(device)
            q = (q - q.mean(-1, keepdim=True)) / (q.std(-1, keepdim=True, unbiased=False) + 1e-6)
            qs.append(q)
        return (sum(qs) / len(qs)).argmax(-1)
    if mode == "vote":
        # Majority vote across seeds; tie-break conservatively toward 1 (hold)
        acts = th.stack([ag.q(obs.to(ag.device)).argmax(-1).to(device) for ag in agents], dim=0)  # (K, B)
        c0 = (acts == 0).sum(dim=0)
        c1 = (acts == 1).sum(dim=0)
        c2 = (acts == 2).sum(dim=0)
        out = th.ones_like(c1)
        out = th.where((c0 > c1) & (c0 > c2), th.zeros_like(out), out)
        out = th.where((c2 > c1) & (c2 > c0), th.full_like(out, 2), out)
        return out
    raise ValueError(f"Unknown ensemble mode: {mode}")


@th.no_grad()
def run_gated_batch(agents, market: Market, cfg: EnvConfig, mode: str,
                    gate_matrix: th.Tensor | None = None,
                    cap_levels: th.Tensor | None = None):
    """Vectorized evaluation of K gate configurations in parallel on `market` (`mode='parallel'`).

    `gate_matrix`: BoolTensor of shape `(market.n, K)` where True = gate triggered.
    `cap_levels`:  LongTensor of shape `(K,)` with cap level in `{0, 1}`.
    If `gate_matrix` is None, runs K=1 ungated policy.
    Returns list of K metric dicts (each including `avg_pos_pct` and `gate_active_pct`).
    """
    K = 1 if gate_matrix is None else int(gate_matrix.shape[1])
    env = TradingEnv(market, cfg, num_envs=K, mode="parallel", seed=0)
    obs = env.reset()
    T = env.ep_steps
    rec = {k: np.empty((T, K), dtype=np.float64) for k in ("eq_prev", "eq_next", "level", "traded", "cost")}
    bar = np.empty(T, dtype=np.int64)
    gate_hits = np.zeros(K, dtype=np.int64)

    for t in range(T):
        idx0 = int(env.idx[0])
        bar[t] = idx0
        action = _ensemble_action(agents, obs, mode, market.device)
        if gate_matrix is not None:
            trig = gate_matrix[idx0]                                    # (K,) bool
            if bool(trig.any()):
                gate_hits += trig.cpu().numpy().astype(np.int64)
                cur = env.level
                step_down = trig & (cur > cap_levels)
                block_grow = trig & (cur == cap_levels) & (action == 2)
                action = th.where(step_down, th.zeros_like(action), action)
                action = th.where(block_grow, th.ones_like(action), action)
        obs, _, _, info = env.step(action)
        for k in rec:
            rec[k][t] = info[k].double().cpu().numpy()

    out = []
    for k in range(K):
        eq_prev = rec["eq_prev"][:, k]
        eq_prev_safe = np.maximum(eq_prev, 1e-12)
        ret = np.where(eq_prev > 0, rec["eq_next"][:, k] / eq_prev_safe - 1.0, 0.0)
        lvl = rec["level"][:, k]
        bt = {
            "returns": ret,
            "level": lvl.astype(np.int8),
            "traded": rec["traded"][:, k] / eq_prev_safe,
            "cost": rec["cost"][:, k] / eq_prev_safe,
            "time_ns": market.time_ns[bar],
            "equity": np.concatenate([[1.0], np.cumprod(1.0 + ret)]),
        }
        m = compute_metrics(bt, cfg.periods_per_year)
        m["avg_pos_pct"] = float(100.0 * np.mean(np.abs(lvl) / cfg.max_position * cfg.position_frac))
        m["gate_active_pct"] = float(100.0 * gate_hits[k] / max(1, T))
        out.append(m)
    return out


def evaluate_policy_family(family_name: str, agent_groups: list[tuple[str, list, str]],
                           markets: dict, npz: dict, base_cfg: EnvConfig,
                           overlay_specs: list[tuple[str, str]]):
    """Evaluate base + all overlays + combo + true-exposure-matched scaling on a family."""
    tr_has_tw = npz["train"]["has_tweets_4h"] > 0.5
    dev = markets["val"].device
    rows = []

    # 1. Ungated baseline
    base_val_pos = {}
    for mname, ags, mode in agent_groups:
        for sp in SPLITS:
            m = run_gated_batch(ags, markets[sp], base_cfg, mode=mode)[0]
            if sp == "val":
                base_val_pos[mname] = m["avg_pos_pct"]
            rows.append({"family": family_name, "member": mname, "policy": "A_base", "split": sp, "params": "none", **m})

    # 2. Vectorized validation grid search for each single-signal overlay
    grid = [(q, cap) for q in QS for cap in (0, 1)]
    cap_vec = th.tensor([cap for _, cap in grid], dtype=th.long, device=dev)
    selected = {}

    for pname, sig_key in overlay_specs:
        tr_dist = npz["train"][sig_key][tr_has_tw]
        thrs = [float(np.quantile(tr_dist, q)) for q, _ in grid]
        val_sig = npz["val"][sig_key]
        val_gate_mat = th.tensor(
            np.column_stack([val_sig > thr for thr in thrs]),
            dtype=th.bool, device=dev,
        )
        # Run all 12 (q, cap) configs simultaneously per member
        member_val_grid = [
            run_gated_batch(ags, markets["val"], base_cfg, mode=mode,
                            gate_matrix=val_gate_mat, cap_levels=cap_vec)
            for _, ags, mode in agent_groups
        ]
        best_idx, best_score = None, None
        for gi in range(len(grid)):
            mean_sh = float(np.mean([mv[gi]["sharpe"] for mv in member_val_grid]))
            mean_mdd = float(np.mean([mv[gi]["max_drawdown_pct"] for mv in member_val_grid]))
            score = (mean_sh, -mean_mdd)
            if best_score is None or score > best_score:
                best_score, best_idx = score, gi

        best_q, best_cap = grid[best_idx]
        best_thr = thrs[best_idx]
        best_val_ms = [mv[best_idx] for mv in member_val_grid]
        selected[pname] = (sig_key, best_q, best_thr, best_cap, best_val_ms, best_score)
        pstr = f"q={best_q:.2f},cap={50*best_cap}%"
        print(f"  [{family_name}] {pname:18s} -> val-selected {pstr} (thr={best_thr:.5f}) | val mean Sharpe {best_score[0]:+.3f}, MDD {-best_score[1]:.2f}%", flush=True)

        # Evaluate frozen (best_thr, best_cap) once on val/test/stress_bear
        cap_1 = th.tensor([best_cap], dtype=th.long, device=dev)
        for sp in SPLITS:
            gmat = th.tensor((npz[sp][sig_key] > best_thr)[:, None], dtype=th.bool, device=dev)
            for (mname, ags, mode), val_cached in zip(agent_groups, best_val_ms):
                m = val_cached if sp == "val" else run_gated_batch(ags, markets[sp], base_cfg, mode=mode, gate_matrix=gmat, cap_levels=cap_1)[0]
                rows.append({"family": family_name, "member": mname, "policy": pname, "split": sp, "params": pstr, **m})

    # Identify val-winning v2 LLM gate (strictly on val!)
    v2_cands = [k for k in selected if k.startswith("F_llm_v2_")]
    best_v2_name = max(v2_cands, key=lambda k: selected[k][5]) if v2_cands else overlay_specs[-1][0]
    print(f"  [{family_name}] val-best v2 LLM gate: {best_v2_name}", flush=True)

    # 3. Zero-extra-tuning combo gate: E_vol_gate OR val-best v2 LLM gate
    if "E_vol_gate" in selected and best_v2_name in selected:
        sk_v, q_v, thr_v, cap_v, _, _ = selected["E_vol_gate"]
        sk_l, q_l, thr_l, cap_l, _, _ = selected[best_v2_name]
        combo_cap = min(cap_v, cap_l)
        cap_1 = th.tensor([combo_cap], dtype=th.long, device=dev)
        pstr = f"vol({q_v:.2f})|{best_v2_name.replace('F_llm_v2_','')}({q_l:.2f}),cap={50*combo_cap}%"
        for sp in SPLITS:
            trig = (npz[sp][sk_v] > thr_v) | (npz[sp][sk_l] > thr_l)
            gmat = th.tensor(trig[:, None], dtype=th.bool, device=dev)
            for mname, ags, mode in agent_groups:
                m = run_gated_batch(ags, markets[sp], base_cfg, mode=mode, gate_matrix=gmat, cap_levels=cap_1)[0]
                rows.append({"family": family_name, "member": mname, "policy": "F_combo_vol_llm", "split": sp, "params": pstr, **m})

    # 4. True mean-position-weight-matched constant scaling control (matches val-best v2 LLM gate on val)
    ref_val_ms = selected[best_v2_name][4]
    for (mname, ags, mode), ref_m in zip(agent_groups, ref_val_ms):
        base_pos = max(base_val_pos[mname], 1e-6)
        scale_ratio = float(min(1.0, max(0.05, ref_m["avg_pos_pct"] / base_pos)))
        scaled_cfg = EnvConfig(**{**base_cfg.__dict__, "position_frac": scale_ratio})
        pstr = f"frac={100*scale_ratio:.1f}%(match {best_v2_name.replace('F_llm_v2_','')})"
        for sp in SPLITS:
            m = run_gated_batch(ags, markets[sp], scaled_cfg, mode=mode)[0]
            rows.append({"family": family_name, "member": mname, "policy": "A_scaled_match", "split": sp, "params": pstr, **m})

    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="E28b: Zero-retraining v2 LLM risk-overlay evaluation")
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--e25-dir", required=True)
    ap.add_argument("--gru-dir", default="")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    prep_dir = Path(args.prepared)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    e25_root = Path(args.e25_dir)
    gru_dir = Path(args.gru_dir) if args.gru_dir else (e25_root / "gru_5m_dim8_oof_s0")
    dev = seeding.pick_device(args.device)

    # Verify v2 signals exist
    npz = {sp: np.load(prep_dir / f"market_{sp}.npz") for sp in ("train",) + SPLITS}
    req_cols = ("vol_24h", "has_tweets_4h", "tail_risk_4h", "risk_ema24h", "tail_ema24h", "tail_ema72h", "tail_eq_ema72h")
    for k in req_cols:
        if k not in npz["val"].files:
            raise KeyError(f"Missing {k!r} in {prep_dir}/market_val.npz — rebuild with prepare_multiregime_5m.py --tweets-4h tweets_4h_signals_v2.csv")

    base_cfg = EnvConfig(
        state="A", factor_dim=8, bar_minutes=5, step_gap=12,
        allow_short=False, max_position=2, holding_norm_bars=288,
        reward="drawdown_penalized", reward_scale=100.0, reward_kwargs={"lam": 0.5},
    )
    markets = {sp: Market(prep_dir, gru_dir, sp, base_cfg, dev) for sp in SPLITS}

    # Buy & Hold val reference
    bh_val_m = run_gated_batch([], markets["val"], base_cfg, mode="buy_and_hold")[0]
    bh_val_sharpe = float(bh_val_m["sharpe"])
    print(f"Buy & Hold val Sharpe reference: {bh_val_sharpe:+.4f}")

    # Load all validation-passing E25/E26 Arm A checkpoints
    agents, kept_seeds = [], []
    for s in range(5):
        rdir = e25_root / "rl" / "models" / "e25_1h_dd" / f"ddqn_A_drawdown_penalized_long_cash_g2_s{s}"
        if not (rdir / "metrics.json").exists():
            continue
        row = json.loads((rdir / "metrics.json").read_text())["row"]
        if float(row["val_sharpe"]) > bh_val_sharpe:
            _, ag, _, _, _ = load_saved(rdir, device=str(dev), use_fallback=False)
            ag.q.eval()
            agents.append((f"s{s}", ag))
            kept_seeds.append(s)

    if not agents:
        raise RuntimeError(f"No validation-passing E25 1h_dd seeds found under {e25_root}")
    print(f"Loaded {len(agents)} validation-passing Arm A seeds: {kept_seeds}")

    overlay_specs = [
        ("E_vol_gate", "vol_24h"),
        ("F_llm_v1_raw", "tail_risk_4h"),
        ("F_llm_v2_risk24h", "risk_ema24h"),
        ("F_llm_v2_tail24h", "tail_ema24h"),
        ("F_llm_v2_tail72h", "tail_ema72h"),
        ("F_llm_v2_eq72h", "tail_eq_ema72h"),
    ]

    keep_cols = [
        "family", "member", "policy", "split", "params",
        "sharpe", "romad", "cum_return_pct", "max_drawdown_pct",
        "num_trades", "avg_pos_pct", "exposure_pct", "gate_active_pct",
    ]

    # Family 1: Individual active seeds (s0..s3) -> 4-seed mean +/- std + paired contrasts
    print("\n=== FAMILY 1: INDIVIDUAL ACTIVE ARM-A SEEDS (4-SEED MEAN +/- STD) ===")
    df_indiv = evaluate_policy_family(
        "indiv_seeds",
        [(name, [ag], "single") for name, ag in agents],
        markets, npz, base_cfg, overlay_specs,
    )[keep_cols]
    df_indiv.to_csv(out_root / "e28b_indiv_per_seed.csv", index=False)

    summ = df_indiv.groupby(["split", "policy"])[
        ["sharpe", "romad", "cum_return_pct", "max_drawdown_pct", "num_trades", "avg_pos_pct", "gate_active_pct"]
    ].agg(["mean", "std"])
    summ.to_csv(out_root / "e28b_indiv_summary.csv")
    print(summ.round(3).to_string())

    # Paired contrasts across the active seeds
    contrasts = []
    pairs = [
        ("F_llm_v2_eq72h", "A_base", "v2_eq72h - A_base"),
        ("F_llm_v2_eq72h", "F_llm_v1_raw", "v2_eq72h - v1_raw (mitigation gain)"),
        ("F_llm_v2_eq72h", "E_vol_gate", "v2_eq72h - E_vol_gate"),
        ("F_llm_v2_eq72h", "A_scaled_match", "v2_eq72h - A_scaled (timing value)"),
        ("F_llm_v2_tail72h", "A_base", "v2_tail72h - A_base"),
        ("F_llm_v2_tail72h", "F_llm_v1_raw", "v2_tail72h - v1_raw"),
        ("F_llm_v2_tail72h", "E_vol_gate", "v2_tail72h - E_vol_gate"),
        ("F_llm_v2_risk24h", "E_vol_gate", "v2_risk24h - E_vol_gate"),
        ("F_combo_vol_llm", "E_vol_gate", "combo(vol|llm) - E_vol_gate"),
    ]
    for sp in SPLITS:
        piv = df_indiv[df_indiv["split"] == sp].pivot(
            index="member", columns="policy", values=["sharpe", "romad", "cum_return_pct", "max_drawdown_pct"]
        )
        for p2, p1, label in pairs:
            if p2 in piv["sharpe"].columns and p1 in piv["sharpe"].columns:
                ds = piv["sharpe"][p2] - piv["sharpe"][p1]
                dc = piv["romad"][p2] - piv["romad"][p1]
                dr = piv["cum_return_pct"][p2] - piv["cum_return_pct"][p1]
                dm = piv["max_drawdown_pct"][p2] - piv["max_drawdown_pct"][p1]
                contrasts.append({
                    "split": sp, "contrast": label, "n": len(ds),
                    "d_sharpe": ds.mean(), "d_sharpe_std": ds.std(ddof=1) if len(ds) > 1 else np.nan,
                    "d_romad": dc.mean(), "d_ret_pct": dr.mean(), "d_mdd_pp": dm.mean(),
                    "wins_mdd": int((dm < 0).sum()), "wins_sharpe": int((ds > 0).sum()),
                })
    cdf = pd.DataFrame(contrasts)
    cdf.to_csv(out_root / "e28b_indiv_contrasts.csv", index=False)
    print("\n=== PAIRED CONTRASTS ON ACTIVE SEEDS (NEGATIVE d_mdd_pp = LOWER DRAWDOWN) ===")
    print(cdf.round(3).to_string(index=False))

    # Family 2: Scale-invariant ensembles (A_zscore, A_vote)
    print("\n=== FAMILY 2: PROPER SCALE-INVARIANT ENSEMBLES (A_zscore & A_vote) ===")
    ag_list = [ag for _, ag in agents]
    df_z = evaluate_policy_family("A_zscore", [("zscore", ag_list, "zscore")], markets, npz, base_cfg, overlay_specs)[keep_cols]
    df_v = evaluate_policy_family("A_vote", [("vote", ag_list, "vote")], markets, npz, base_cfg, overlay_specs)[keep_cols]
    df_ens = pd.concat([df_z, df_v], ignore_index=True)
    df_ens.to_csv(out_root / "e28b_ensembles.csv", index=False)
    print(df_ens[["family", "split", "policy", "params", "sharpe", "romad", "cum_return_pct", "max_drawdown_pct", "num_trades", "avg_pos_pct"]].round(3).to_string(index=False))

    # Family 3: Deterministic Buy & Hold risk-overlay baseline (zero RL seed variance)
    print("\n=== FAMILY 3: DETERMINISTIC BUY & HOLD OVERLAYS (PURE SIGNAL ISOLATION) ===")
    df_bh = evaluate_policy_family("buy_and_hold", [("bh", [], "buy_and_hold")], markets, npz, base_cfg, overlay_specs)[keep_cols]
    df_bh.to_csv(out_root / "e28b_bh_overlays.csv", index=False)
    print(df_bh[["split", "policy", "params", "sharpe", "romad", "cum_return_pct", "max_drawdown_pct", "num_trades", "avg_pos_pct"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
