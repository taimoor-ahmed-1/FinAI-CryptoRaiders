"""E29: Composite LLM Stress Index (Risk + Bearish Sentiment) & 2-Tier Graded Risk Budgeting (100%/50%/0%).

Zero RL retraining, zero API cost, zero new Drive uploads (uses cached `tweets_4h_signals_v2.csv`
and frozen E25/E26 `1h_dd` active checkpoints).

Upgrades E28b/c's binary single-signal LLM risk gate in two orthogonal directions:
  1. Composite LLM Stress Index (combines BOTH sentiment & risk channels, train-standardized):
     - `stress_tb` = 0.5 * z(tail_eq_ema72h) + 0.5 * z(bear_ema72h)
       (Tail-risk panic breadth + Bearish sentiment breadth; partial corr with fut_dd72h = -0.155, t = -11.4)
     - `stress_rs` = z(tail_eq_ema72h) - 0.5 * z(sent_ema24h)
       (Tail-risk panic minus 24h bullish sentiment; prevents false exits during bullish FOMO)
  2. 2-Tier Graded Risk Budgeting (matches the RL agent's {0%, 50%, 100%} graded action space):
     - sig < thr_lo              -> allow 100% (level 2)
     - thr_lo <= sig < thr_hi    -> cap at 50% (level 1, trims exposure without full liquidation)
     - sig >= thr_hi             -> cap at 0%  (level 0, full crash shield)

Clean Ablation Ladder (all quantiles calibrated strictly on `train` 2024-01..2025-01,
thresholds selected strictly on `val`, held-out `test` & `stress_bear` evaluated once):
  A_base          : ungated RL / Buy & Hold
  E_vol_gate      : market 24h realized-vol binary gate
  F_bin_eq72h     : E28b/c baseline (binary cliff on `tail_eq_ema72h`)
  F_grd_eq72h     : 2-tier graded (100/50/0%) on `tail_eq_ema72h`        [isolates graded sizing]
  F_bin_stress_tb : binary cliff on `stress_tb` (Risk + Bearish Sent)     [isolates composite signal]
  F_grd_stress_tb : 2-tier graded (100/50/0%) on `stress_tb`              [both upgrades combined]
  F_grd_stress_rs : 2-tier graded (100/50/0%) on `stress_rs` (Risk - Sent)
  F_combo_grd_tb  : hybrid min(E_vol_cap, F_grd_stress_tb_cap)            [zero extra tuning]
  A_scaled_match  : exact val mean-position-weight-matched constant scaling control

Includes fast Politis & Romano (1994) stationary block-bootstrap (B=2000, 24h blocks)
and exports equity/drawdown curves (`e29_curves.npz`).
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
from rltrade.metrics import compute_metrics, max_drawdown
from rltrade.runner import load_saved

SPLITS = ("val", "test", "stress_bear")
QS_BIN = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
Q_LO_GRID = (0.55, 0.65, 0.70, 0.75)
Q_HI_GRID = (0.80, 0.85, 0.90, 0.95)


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
        acts = th.stack([ag.q(obs.to(ag.device)).argmax(-1).to(device) for ag in agents], dim=0)
        c0 = (acts == 0).sum(dim=0)
        c1 = (acts == 1).sum(dim=0)
        c2 = (acts == 2).sum(dim=0)
        out = th.ones_like(c1)
        out = th.where((c0 > c1) & (c0 > c2), th.zeros_like(out), out)
        out = th.where((c2 > c1) & (c2 > c0), th.full_like(out, 2), out)
        return out
    raise ValueError(f"Unknown mode: {mode}")


@th.no_grad()
def run_capped_batch(agents, market: Market, cfg: EnvConfig, mode: str,
                     cap_matrix: th.Tensor | None = None,
                     return_bts: bool = False):
    """Vectorized evaluation of K cap schedules in parallel (`mode='parallel'`).

    `cap_matrix`: LongTensor of shape `(market.n, K)` with values in `{0, 1, 2}`
                  representing the maximum allowed position level at each 5m bar.
                  (`2` = uncapped 100%, `1` = capped 50%, `0` = capped 0% cash).
    If `cap_matrix` is None, runs K=1 uncapped policy.
    """
    K = 1 if cap_matrix is None else int(cap_matrix.shape[1])
    env = TradingEnv(market, cfg, num_envs=K, mode="parallel", seed=0)
    obs = env.reset()
    T = env.ep_steps
    rec = {k: np.empty((T, K), dtype=np.float64) for k in ("eq_prev", "eq_next", "level", "traded", "cost")}
    bar = np.empty(T, dtype=np.int64)
    cap_hits = np.zeros(K, dtype=np.int64)

    for t in range(T):
        idx0 = int(env.idx[0])
        bar[t] = idx0
        action = _ensemble_action(agents, obs, mode, market.device)
        if cap_matrix is not None:
            caps = cap_matrix[idx0]                                     # (K,) in {0, 1, 2}
            capped = caps < cfg.max_position
            if bool(capped.any()):
                cap_hits += capped.cpu().numpy().astype(np.int64)
                cur = env.level
                step_down = cur > caps
                block_grow = (cur == caps) & (action == 2)
                action = th.where(step_down, th.zeros_like(action), action)
                action = th.where(block_grow, th.ones_like(action), action)
        obs, _, _, info = env.step(action)
        for k in rec:
            rec[k][t] = info[k].double().cpu().numpy()

    mets, bts = [], []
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
        m["gate_active_pct"] = float(100.0 * cap_hits[k] / max(1, T))
        mets.append(m)
        if return_bts:
            bts.append(bt)
    return (mets, bts) if return_bts else mets


def block_bootstrap_pvalue(r_cand: np.ndarray, r_base: np.ndarray, ppy: float,
                           n_boot: int = 2000, mean_block: int = 24, seed: int = 42) -> dict:
    """Fast vectorized Politis & Romano (1994) stationary block bootstrap (B=2000, block=24h)."""
    rng = np.random.default_rng(seed)
    T = min(len(r_cand), len(r_base))
    rc, rb = r_cand[:T].astype(np.float64), r_base[:T].astype(np.float64)
    ann = np.sqrt(ppy)

    def _stats_1d(r):
        sd = r.std(ddof=1)
        sh = float(r.mean() / sd * ann) if sd > 1e-12 else 0.0
        eq = np.concatenate([[1.0], np.cumprod(1.0 + r)])
        return sh, 100.0 * (eq[-1] - 1.0), 100.0 * max_drawdown(eq)

    sh_c, ret_c, mdd_c = _stats_1d(rc)
    sh_b, ret_b, mdd_b = _stats_1d(rb)

    # Pre-generate stationary block indices in batches of 200 for speed & low RAM
    p_new = 1.0 / max(1, mean_block)
    d_sh, d_ret, d_mdd = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    pos = 0
    while pos < n_boot:
        bs = min(200, n_boot - pos)
        idx = np.empty((bs, T), dtype=np.int64)
        idx[:, 0] = rng.integers(0, T, size=bs)
        jumps = rng.random((bs, T)) < p_new
        starts = rng.integers(0, T, size=(bs, T))
        for t in range(1, T):
            idx[:, t] = np.where(jumps[:, t], starts[:, t], (idx[:, t - 1] + 1) % T)

        rc_b = rc[idx]
        rb_b = rb[idx]
        # Vectorized Sharpe
        sc = np.where(rc_b.std(axis=1, ddof=1) > 1e-12, rc_b.mean(axis=1) / np.maximum(rc_b.std(axis=1, ddof=1), 1e-12) * ann, 0.0)
        sb = np.where(rb_b.std(axis=1, ddof=1) > 1e-12, rb_b.mean(axis=1) / np.maximum(rb_b.std(axis=1, ddof=1), 1e-12) * ann, 0.0)
        # Vectorized equity & MDD
        eqc = np.cumprod(1.0 + rc_b, axis=1)
        eqb = np.cumprod(1.0 + rb_b, axis=1)
        eqc_full = np.concatenate([np.ones((bs, 1)), eqc], axis=1)
        eqb_full = np.concatenate([np.ones((bs, 1)), eqb], axis=1)
        mddc = 100.0 * np.maximum(0.0, -(eqc_full / np.maximum.accumulate(eqc_full, axis=1) - 1.0).min(axis=1))
        mddb = 100.0 * np.maximum(0.0, -(eqb_full / np.maximum.accumulate(eqb_full, axis=1) - 1.0).min(axis=1))

        d_sh[pos:pos + bs] = sc - sb
        d_ret[pos:pos + bs] = 100.0 * (eqc[:, -1] - eqb[:, -1])
        d_mdd[pos:pos + bs] = mddc - mddb
        pos += bs

    return {
        "d_sharpe": sh_c - sh_b,
        "p_sharpe": float(np.mean(d_sh <= 0.0)),
        "d_ret_pct": ret_c - ret_b,
        "p_ret": float(np.mean(d_ret <= 0.0)),
        "d_mdd_pp": mdd_c - mdd_b,
        "p_mdd": float(np.mean(d_mdd >= 0.0)),
    }


def build_composite_signals(npz: dict) -> dict:
    """Construct strictly causal train-standardized composite LLM stress signals on every split."""
    tr_has = npz["train"]["has_tweets_4h"] > 0.5
    stats = {}
    for col in ("tail_eq_ema72h", "bear_ema72h", "sent_ema24h"):
        arr = npz["train"][col][tr_has].astype(np.float64)
        stats[col] = (float(arr.mean()), float(arr.std() + 1e-8))

    out = {}
    for sp in ("train",) + SPLITS:
        m = npz[sp]
        zt = (m["tail_eq_ema72h"].astype(np.float64) - stats["tail_eq_ema72h"][0]) / stats["tail_eq_ema72h"][1]
        zb = (m["bear_ema72h"].astype(np.float64) - stats["bear_ema72h"][0]) / stats["bear_ema72h"][1]
        zs = (m["sent_ema24h"].astype(np.float64) - stats["sent_ema24h"][0]) / stats["sent_ema24h"][1]
        out[sp] = {
            "vol_24h": m["vol_24h"].astype(np.float64),
            "tail_eq_ema72h": m["tail_eq_ema72h"].astype(np.float64),
            "stress_tb": 0.5 * zt + 0.5 * zb,
            "stress_rs": zt - 0.5 * zs,
            "has_tweets_4h": m["has_tweets_4h"],
        }
    return out


def evaluate_family(family_name: str, agent_groups: list, markets: dict,
                    sigs: dict, base_cfg: EnvConfig, save_curves: dict | None = None):
    tr_has = sigs["train"]["has_tweets_4h"] > 0.5
    dev = markets["val"].device
    rows, bt_store = [], {}

    def _select_binary(sig_key):
        grid = [(q, cap) for q in QS_BIN for cap in (0, 1)]
        tr_dist = sigs["train"][sig_key][tr_has]
        thrs = [float(np.quantile(tr_dist, q)) for q, _ in grid]
        val_sig = sigs["val"][sig_key]
        cols = [np.where(val_sig > thr, cap, 2) for thr, (_, cap) in zip(thrs, grid)]
        cmat = th.tensor(np.column_stack(cols), dtype=th.long, device=dev)
        m_val = [run_capped_batch(ags, markets["val"], base_cfg, mode=mode, cap_matrix=cmat)
                 for _, ags, mode in agent_groups]
        best_i, best_sc = None, None
        for i in range(len(grid)):
            sc = (float(np.mean([mv[i]["sharpe"] for mv in m_val])), -float(np.mean([mv[i]["max_drawdown_pct"] for mv in m_val])))
            if best_sc is None or sc > best_sc:
                best_sc, best_i = sc, i
        q, cap = grid[best_i]
        thr = thrs[best_i]
        return q, thr, cap, best_sc

    def _select_graded(sig_key):
        grid = [(ql, qh) for ql in Q_LO_GRID for qh in Q_HI_GRID if ql < qh]
        tr_dist = sigs["train"][sig_key][tr_has]
        thr_pairs = [(float(np.quantile(tr_dist, ql)), float(np.quantile(tr_dist, qh))) for ql, qh in grid]
        val_sig = sigs["val"][sig_key]
        cols = [np.where(val_sig >= th_hi, 0, np.where(val_sig >= th_lo, 1, 2)) for th_lo, th_hi in thr_pairs]
        cmat = th.tensor(np.column_stack(cols), dtype=th.long, device=dev)
        m_val = [run_capped_batch(ags, markets["val"], base_cfg, mode=mode, cap_matrix=cmat)
                 for _, ags, mode in agent_groups]
        best_i, best_sc = None, None
        for i in range(len(grid)):
            sc = (float(np.mean([mv[i]["sharpe"] for mv in m_val])), -float(np.mean([mv[i]["max_drawdown_pct"] for mv in m_val])))
            if best_sc is None or sc > best_sc:
                best_sc, best_i = sc, i
        ql, qh = grid[best_i]
        th_lo, th_hi = thr_pairs[best_i]
        return ql, qh, th_lo, th_hi, best_sc

    q_v, thr_v, cap_v, sc_v = _select_binary("vol_24h")
    q_eq, thr_eq, cap_eq, sc_eq = _select_binary("tail_eq_ema72h")
    ql_eq, qh_eq, tlo_eq, thi_eq, sc_geq = _select_graded("tail_eq_ema72h")
    q_tb, thr_tb, cap_tb, sc_tb = _select_binary("stress_tb")
    ql_tb, qh_tb, tlo_tb, thi_tb, sc_gtb = _select_graded("stress_tb")
    ql_rs, qh_rs, tlo_rs, thi_rs, sc_grs = _select_graded("stress_rs")

    print(f"  [{family_name}] E_vol          -> q={q_v:.2f},cap={50*cap_v}% | val {sc_v[0]:+.3f} (MDD {-sc_v[1]:.1f}%)", flush=True)
    print(f"  [{family_name}] F_bin_eq72h    -> q={q_eq:.2f},cap={50*cap_eq}% | val {sc_eq[0]:+.3f} (MDD {-sc_eq[1]:.1f}%)", flush=True)
    print(f"  [{family_name}] F_grd_eq72h    -> q=({ql_eq:.2f},{qh_eq:.2f}) | val {sc_geq[0]:+.3f} (MDD {-sc_geq[1]:.1f}%)", flush=True)
    print(f"  [{family_name}] F_bin_stress_tb-> q={q_tb:.2f},cap={50*cap_tb}% | val {sc_tb[0]:+.3f} (MDD {-sc_tb[1]:.1f}%)", flush=True)
    print(f"  [{family_name}] F_grd_stress_tb-> q=({ql_tb:.2f},{qh_tb:.2f}) | val {sc_gtb[0]:+.3f} (MDD {-sc_gtb[1]:.1f}%)", flush=True)
    print(f"  [{family_name}] F_grd_stress_rs-> q=({ql_rs:.2f},{qh_rs:.2f}) | val {sc_grs[0]:+.3f} (MDD {-sc_grs[1]:.1f}%)", flush=True)

    # Identify val-winning graded LLM policy (strictly on val!) for combo & scaled control
    grd_cands = [
        ("F_grd_eq72h", sc_geq, lambda sp: np.where(sigs[sp]["tail_eq_ema72h"] >= thi_eq, 0, np.where(sigs[sp]["tail_eq_ema72h"] >= tlo_eq, 1, 2)), f"eq72({ql_eq:.2f},{qh_eq:.2f})"),
        ("F_grd_stress_tb", sc_gtb, lambda sp: np.where(sigs[sp]["stress_tb"] >= thi_tb, 0, np.where(sigs[sp]["stress_tb"] >= tlo_tb, 1, 2)), f"tb({ql_tb:.2f},{qh_tb:.2f})"),
        ("F_grd_stress_rs", sc_grs, lambda sp: np.where(sigs[sp]["stress_rs"] >= thi_rs, 0, np.where(sigs[sp]["stress_rs"] >= tlo_rs, 1, 2)), f"rs({ql_rs:.2f},{qh_rs:.2f})"),
    ]
    best_grd_name, _, best_grd_fn, best_grd_tag = max(grd_cands, key=lambda x: x[1])
    print(f"  [{family_name}] val-best graded LLM gate: {best_grd_name}", flush=True)

    vol_cap_fn = lambda sp: np.where(sigs[sp]["vol_24h"] > thr_v, cap_v, 2)
    policies = [
        ("A_base", None, "none"),
        ("E_vol_gate", vol_cap_fn, f"q={q_v:.2f},cap={50*cap_v}%"),
        ("F_bin_eq72h", lambda sp: np.where(sigs[sp]["tail_eq_ema72h"] > thr_eq, cap_eq, 2), f"q={q_eq:.2f},cap={50*cap_eq}%"),
        ("F_grd_eq72h", lambda sp: np.where(sigs[sp]["tail_eq_ema72h"] >= thi_eq, 0, np.where(sigs[sp]["tail_eq_ema72h"] >= tlo_eq, 1, 2)), f"q=({ql_eq:.2f},{qh_eq:.2f})"),
        ("F_bin_stress_tb", lambda sp: np.where(sigs[sp]["stress_tb"] > thr_tb, cap_tb, 2), f"q={q_tb:.2f},cap={50*cap_tb}%"),
        ("F_grd_stress_tb", lambda sp: np.where(sigs[sp]["stress_tb"] >= thi_tb, 0, np.where(sigs[sp]["stress_tb"] >= tlo_tb, 1, 2)), f"q=({ql_tb:.2f},{qh_tb:.2f})"),
        ("F_grd_stress_rs", lambda sp: np.where(sigs[sp]["stress_rs"] >= thi_rs, 0, np.where(sigs[sp]["stress_rs"] >= tlo_rs, 1, 2)), f"q=({ql_rs:.2f},{qh_rs:.2f})"),
        ("F_combo_grd_best", lambda sp: np.minimum(vol_cap_fn(sp), best_grd_fn(sp)), f"vol({q_v:.2f})&{best_grd_tag}"),
        ("F_combo_grd_tb", lambda sp: np.minimum(vol_cap_fn(sp), np.where(sigs[sp]["stress_tb"] >= thi_tb, 0, np.where(sigs[sp]["stress_tb"] >= tlo_tb, 1, 2))), f"vol({q_v:.2f})&tb({ql_tb:.2f},{qh_tb:.2f})"),
    ]

    val_pos_base, val_pos_ref = {}, {}
    for pname, cap_fn, pstr in policies:
        for sp in SPLITS:
            cmat = None if cap_fn is None else th.tensor(cap_fn(sp)[:, None], dtype=th.long, device=dev)
            for mname, ags, mode in agent_groups:
                ms, bts = run_capped_batch(ags, markets[sp], base_cfg, mode=mode, cap_matrix=cmat, return_bts=True)
                m, bt = ms[0], bts[0]
                if sp == "val":
                    if pname == "A_base":
                        val_pos_base[mname] = m["avg_pos_pct"]
                    elif pname == best_grd_name:
                        val_pos_ref[mname] = m["avg_pos_pct"]
                rows.append({"family": family_name, "member": mname, "policy": pname, "split": sp, "params": pstr, **m})
                if len(agent_groups) == 1:
                    bt_store[(pname, sp)] = bt
                    if save_curves is not None:
                        save_curves[f"{family_name}__{pname}__{sp}__equity"] = bt["equity"]
                        save_curves[f"{family_name}__{pname}__{sp}__level"] = bt["level"]
                        save_curves[f"{family_name}__{pname}__{sp}__time_ns"] = bt["time_ns"]

    # Exposure-matched constant scaling control matching val-best graded LLM gate on val
    for mname, ags, mode in agent_groups:
        ratio = float(min(1.0, max(0.05, val_pos_ref[mname] / max(val_pos_base[mname], 1e-6))))
        scaled_cfg = EnvConfig(**{**base_cfg.__dict__, "position_frac": ratio})
        pstr = f"frac={100*ratio:.1f}%(match {best_grd_name})"
        for sp in SPLITS:
            ms, bts = run_capped_batch(ags, markets[sp], scaled_cfg, mode=mode, return_bts=True)
            m, bt = ms[0], bts[0]
            rows.append({"family": family_name, "member": mname, "policy": "A_scaled_match", "split": sp, "params": pstr, **m})
            if len(agent_groups) == 1:
                bt_store[("A_scaled_match", sp)] = bt
                if save_curves is not None:
                    save_curves[f"{family_name}__A_scaled_match__{sp}__equity"] = bt["equity"]

    # Fast stationary block-bootstrap significance tests
    boot_rows = []
    if len(agent_groups) == 1:
        boot_pairs = [
            (best_grd_name, "A_base"),
            (best_grd_name, "E_vol_gate"),
            (best_grd_name, "F_bin_eq72h"),
            (best_grd_name, "A_scaled_match"),
            ("F_combo_grd_best", "A_base"),
            ("F_combo_grd_best", "E_vol_gate"),
            ("F_combo_grd_best", "F_bin_eq72h"),
            ("F_combo_grd_best", "A_scaled_match"),
        ]
        for sp in ("test", "stress_bear"):
            for p_cand, p_base in boot_pairs:
                res = block_bootstrap_pvalue(bt_store[(p_cand, sp)]["returns"], bt_store[(p_base, sp)]["returns"], base_cfg.periods_per_year)
                boot_rows.append({"family": family_name, "split": sp, "cand": p_cand, "base": p_base, **res})

    return pd.DataFrame(rows), pd.DataFrame(boot_rows)


def main():
    ap = argparse.ArgumentParser(description="E29: Composite LLM stress index + 2-tier graded risk budgeting")
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--e25-dir", required=True)
    ap.add_argument("--gru-dir", default="")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--bh-only", action="store_true")
    args = ap.parse_args()

    prep_dir = Path(args.prepared)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    e25_root = Path(args.e25_dir)
    gru_dir = Path(args.gru_dir) if args.gru_dir else (e25_root / "gru_5m_dim8_oof_s0")
    dev = seeding.pick_device(args.device)

    npz = {sp: np.load(prep_dir / f"market_{sp}.npz") for sp in ("train",) + SPLITS}
    for k in ("vol_24h", "has_tweets_4h", "tail_eq_ema72h", "bear_ema72h", "sent_ema24h"):
        if k not in npz["val"].files:
            raise KeyError(f"Missing {k!r} in {prep_dir}/market_val.npz — rebuild with updated prepare_multiregime_5m.py --tweets-4h tweets_4h_signals_v2.csv")

    sigs = build_composite_signals(npz)
    base_cfg = EnvConfig(
        state="A", factor_dim=8, bar_minutes=5, step_gap=12,
        allow_short=False, max_position=2, holding_norm_bars=288,
        reward="drawdown_penalized", reward_scale=100.0, reward_kwargs={"lam": 0.5},
    )
    markets = {sp: Market(prep_dir, gru_dir, sp, base_cfg, dev) for sp in SPLITS}

    keep_cols = [
        "family", "member", "policy", "split", "params",
        "sharpe", "romad", "cum_return_pct", "max_drawdown_pct",
        "num_trades", "costs_pct", "avg_pos_pct", "gate_active_pct",
    ]
    all_dfs, all_boots, curves = [], [], {}

    if not args.bh_only:
        bh_val_sharpe = float(run_capped_batch([], markets["val"], base_cfg, mode="buy_and_hold")[0]["sharpe"])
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
        print(f"Loaded {len(agents)} active Arm A seeds: {kept_seeds}", flush=True)
        ag_list = [ag for _, ag in agents]

        for fname, groups, cdict in [
            ("A_zscore", [("zscore", ag_list, "zscore")], curves),
            ("A_vote", [("vote", ag_list, "vote")], curves),
            ("indiv_seeds", [(name, [ag], "single") for name, ag in agents], None),
        ]:
            print(f"\n=== FAMILY: {fname} ===", flush=True)
            df, bdf = evaluate_family(fname, groups, markets, sigs, base_cfg, save_curves=cdict)
            all_dfs.append(df[keep_cols])
            if len(bdf):
                all_boots.append(bdf)

    print("\n=== FAMILY: buy_and_hold ===", flush=True)
    df_bh, bdf_bh = evaluate_family("buy_and_hold", [("bh", [], "buy_and_hold")], markets, sigs, base_cfg, save_curves=curves)
    all_dfs.append(df_bh[keep_cols])
    if len(bdf_bh):
        all_boots.append(bdf_bh)

    full_df = pd.concat(all_dfs, ignore_index=True)
    full_df.to_csv(out_root / "e29_composite_graded_results.csv", index=False)
    boot_df = pd.concat(all_boots, ignore_index=True) if all_boots else pd.DataFrame()
    boot_df.to_csv(out_root / "e29_bootstrap_pvalues.csv", index=False)
    np.savez_compressed(out_root / "e29_curves.npz", **curves)

    print("\n=== E29 SUMMARY (BY FAMILY x SPLIT x POLICY) ===")
    summ = full_df.groupby(["family", "split", "policy"])[
        ["sharpe", "romad", "cum_return_pct", "max_drawdown_pct", "num_trades", "costs_pct", "avg_pos_pct"]
    ].mean()
    print(summ.round(3).to_string())

    print("\n=== STATIONARY BLOCK-BOOTSTRAP P-VALUES (B=2000, BLOCK=24h) ===")
    print(boot_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
