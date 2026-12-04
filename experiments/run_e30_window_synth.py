"""E30: Head-to-Head Ablation — Per-Tweet LLM Scoring (E29) vs. Window-Level LLM Context Synthesis (E30).

Zero RL retraining (reuses frozen E25/E26 `1h_dd` active checkpoints `s0..s3`; ~4 min on CPU).

Compares our two LLM paradigms strictly apples-to-apples on the exact same 5m BTC splits
(all quantiles fitted on `train` 2024-01..2025-01, thresholds selected strictly on `val`,
held-out `test` & `stress_bear` evaluated once):

  Baselines:
    - A_base          : Ungated RL / Buy & Hold
    - E_vol_gate      : Market 24h realized volatility gate
    - PT_bin_eq72h    : Per-tweet binary 72h tail-risk gate (E28b winner)
    - PT_grd_stress   : Per-tweet 2-tier graded composite stress (E29 winner)

  Window-Level Contextual LLM Synthesis (DeepSeek-V3 over 25 crowd tweets per 4h window):
    - WS_bin_sr72h    : Binary gate on 72h EMA contextual `systemic_risk`
    - WS_grd_sr72h    : 2-tier graded (100/50/0%) on 72h EMA contextual `systemic_risk`
    - WS_grd_s24h     : 2-tier graded on faster 24h contextual stress (`sr + bs - 0.5*ns`)
    - WS_grd_s72h     : 2-tier graded on 72h contextual stress (`sr + bs - 0.5*ns`)
    - HYB_grd_pt_ws   : 2-tier graded ensemble combining per-tweet + window-level LLM synthesis
    - F_combo_ws      : Hybrid `min(E_vol_cap, val-best WS_grd cap)` (zero extra tuning)
    - A_scaled_match  : Exact val mean-position-weight-matched constant scaling control

Includes fast vectorized stationary block-bootstrap (B=2000, 24h blocks) and saves `e30_curves.npz`.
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
                     cap_matrix: th.Tensor | None = None, return_bts: bool = False):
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
            caps = cap_matrix[idx0]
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

        rc_b, rb_b = rc[idx], rb[idx]
        sc = np.where(rc_b.std(axis=1, ddof=1) > 1e-12, rc_b.mean(axis=1) / np.maximum(rc_b.std(axis=1, ddof=1), 1e-12) * ann, 0.0)
        sb = np.where(rb_b.std(axis=1, ddof=1) > 1e-12, rb_b.mean(axis=1) / np.maximum(rb_b.std(axis=1, ddof=1), 1e-12) * ann, 0.0)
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
        "d_sharpe": sh_c - sh_b, "p_sharpe": float(np.mean(d_sh <= 0.0)),
        "d_ret_pct": ret_c - ret_b, "p_ret": float(np.mean(d_ret <= 0.0)),
        "d_mdd_pp": mdd_c - mdd_b, "p_mdd": float(np.mean(d_mdd >= 0.0)),
    }


def build_signals(npz: dict) -> dict:
    tr_has = npz["train"]["has_tweets_4h"] > 0.5
    cols_to_z = (
        "tail_eq_ema72h", "bear_ema72h",
        "ws_sr_ema24h", "ws_bs_ema24h", "ws_ns_ema24h",
        "ws_sr_ema72h", "ws_bs_ema72h", "ws_ns_ema72h",
    )
    stats = {}
    for c in cols_to_z:
        a = npz["train"][c][tr_has].astype(np.float64)
        stats[c] = (float(a.mean()), float(a.std() + 1e-8))

    out = {}
    for sp in ("train",) + SPLITS:
        m = npz[sp]
        z = {c: (m[c].astype(np.float64) - stats[c][0]) / stats[c][1] for c in cols_to_z}
        pt_stress = 0.5 * z["tail_eq_ema72h"] + 0.5 * z["bear_ema72h"]
        ws_s24 = 0.5 * z["ws_sr_ema24h"] + 0.5 * z["ws_bs_ema24h"] - 0.25 * z["ws_ns_ema24h"]
        ws_s72 = 0.5 * z["ws_sr_ema72h"] + 0.5 * z["ws_bs_ema72h"] - 0.25 * z["ws_ns_ema72h"]
        out[sp] = {
            "vol_24h": m["vol_24h"].astype(np.float64),
            "tail_eq_ema72h": m["tail_eq_ema72h"].astype(np.float64),
            "pt_stress": pt_stress,
            "ws_sr_ema72h": m["ws_sr_ema72h"].astype(np.float64),
            "ws_s24": ws_s24,
            "ws_s72": ws_s72,
            "hyb_pt_ws": 0.5 * pt_stress + 0.5 * ws_s72,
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
        cmat = th.tensor(np.column_stack([np.where(val_sig > thr, cap, 2) for thr, (_, cap) in zip(thrs, grid)]), dtype=th.long, device=dev)
        m_val = [run_capped_batch(ags, markets["val"], base_cfg, mode=mode, cap_matrix=cmat) for _, ags, mode in agent_groups]
        best_i, best_sc = None, None
        for i in range(len(grid)):
            sc = (float(np.mean([mv[i]["sharpe"] for mv in m_val])), -float(np.mean([mv[i]["max_drawdown_pct"] for mv in m_val])))
            if best_sc is None or sc > best_sc:
                best_sc, best_i = sc, i
        return grid[best_i][0], thrs[best_i], grid[best_i][1], best_sc

    def _select_graded(sig_key):
        grid = [(ql, qh) for ql in Q_LO_GRID for qh in Q_HI_GRID if ql < qh]
        tr_dist = sigs["train"][sig_key][tr_has]
        thr_pairs = [(float(np.quantile(tr_dist, ql)), float(np.quantile(tr_dist, qh))) for ql, qh in grid]
        val_sig = sigs["val"][sig_key]
        cmat = th.tensor(np.column_stack([np.where(val_sig >= th_hi, 0, np.where(val_sig >= th_lo, 1, 2)) for th_lo, th_hi in thr_pairs]), dtype=th.long, device=dev)
        m_val = [run_capped_batch(ags, markets["val"], base_cfg, mode=mode, cap_matrix=cmat) for _, ags, mode in agent_groups]
        best_i, best_sc = None, None
        for i in range(len(grid)):
            sc = (float(np.mean([mv[i]["sharpe"] for mv in m_val])), -float(np.mean([mv[i]["max_drawdown_pct"] for mv in m_val])))
            if best_sc is None or sc > best_sc:
                best_sc, best_i = sc, i
        ql, qh = grid[best_i]
        return ql, qh, thr_pairs[best_i][0], thr_pairs[best_i][1], best_sc

    q_v, thr_v, cap_v, sc_v = _select_binary("vol_24h")
    q_pt, thr_pt, cap_pt, sc_pt = _select_binary("tail_eq_ema72h")
    ql_pt, qh_pt, tlo_pt, thi_pt, sc_gpt = _select_graded("pt_stress")
    q_wsr, thr_wsr, cap_wsr, sc_wsr = _select_binary("ws_sr_ema72h")
    ql_wsr, qh_wsr, tlo_wsr, thi_wsr, sc_gwsr = _select_graded("ws_sr_ema72h")
    ql_w24, qh_w24, tlo_w24, thi_w24, sc_gw24 = _select_graded("ws_s24")
    ql_w72, qh_w72, tlo_w72, thi_w72, sc_gw72 = _select_graded("ws_s72")
    ql_hyb, qh_hyb, tlo_hyb, thi_hyb, sc_ghyb = _select_graded("hyb_pt_ws")

    for lbl, sc, p in [
        ("E_vol_gate", sc_v, f"q={q_v:.2f},cap={50*cap_v}%"),
        ("PT_bin_eq72h", sc_pt, f"q={q_pt:.2f},cap={50*cap_pt}%"),
        ("PT_grd_stress", sc_gpt, f"q=({ql_pt:.2f},{qh_pt:.2f})"),
        ("WS_bin_sr72h", sc_wsr, f"q={q_wsr:.2f},cap={50*cap_wsr}%"),
        ("WS_grd_sr72h", sc_gwsr, f"q=({ql_wsr:.2f},{qh_wsr:.2f})"),
        ("WS_grd_s24h", sc_gw24, f"q=({ql_w24:.2f},{qh_w24:.2f})"),
        ("WS_grd_s72h", sc_gw72, f"q=({ql_w72:.2f},{qh_w72:.2f})"),
        ("HYB_grd_pt_ws", sc_ghyb, f"q=({ql_hyb:.2f},{qh_hyb:.2f})"),
    ]:
        print(f"  [{family_name}] {lbl:15s} -> {p:16s} | val {sc[0]:+.3f} (MDD {-sc[1]:.1f}%)", flush=True)

    ws_cands = [
        ("WS_grd_sr72h", sc_gwsr, lambda sp: np.where(sigs[sp]["ws_sr_ema72h"] >= thi_wsr, 0, np.where(sigs[sp]["ws_sr_ema72h"] >= tlo_wsr, 1, 2))),
        ("WS_grd_s24h", sc_gw24, lambda sp: np.where(sigs[sp]["ws_s24"] >= thi_w24, 0, np.where(sigs[sp]["ws_s24"] >= tlo_w24, 1, 2))),
        ("WS_grd_s72h", sc_gw72, lambda sp: np.where(sigs[sp]["ws_s72"] >= thi_w72, 0, np.where(sigs[sp]["ws_s72"] >= tlo_w72, 1, 2))),
    ]
    best_ws_name, _, best_ws_fn = max(ws_cands, key=lambda x: x[1])
    print(f"  [{family_name}] val-best window-synth gate: {best_ws_name}", flush=True)

    vol_cap_fn = lambda sp: np.where(sigs[sp]["vol_24h"] > thr_v, cap_v, 2)
    hyb_fn = lambda sp: np.where(sigs[sp]["hyb_pt_ws"] >= thi_hyb, 0, np.where(sigs[sp]["hyb_pt_ws"] >= tlo_hyb, 1, 2))

    policies = [
        ("A_base", None, "none"),
        ("E_vol_gate", vol_cap_fn, f"q={q_v:.2f},cap={50*cap_v}%"),
        ("PT_bin_eq72h", lambda sp: np.where(sigs[sp]["tail_eq_ema72h"] > thr_pt, cap_pt, 2), f"q={q_pt:.2f},cap={50*cap_pt}%"),
        ("PT_grd_stress", lambda sp: np.where(sigs[sp]["pt_stress"] >= thi_pt, 0, np.where(sigs[sp]["pt_stress"] >= tlo_pt, 1, 2)), f"q=({ql_pt:.2f},{qh_pt:.2f})"),
        ("WS_bin_sr72h", lambda sp: np.where(sigs[sp]["ws_sr_ema72h"] > thr_wsr, cap_wsr, 2), f"q={q_wsr:.2f},cap={50*cap_wsr}%"),
        ("WS_grd_sr72h", lambda sp: np.where(sigs[sp]["ws_sr_ema72h"] >= thi_wsr, 0, np.where(sigs[sp]["ws_sr_ema72h"] >= tlo_wsr, 1, 2)), f"q=({ql_wsr:.2f},{qh_wsr:.2f})"),
        ("WS_grd_s24h", lambda sp: np.where(sigs[sp]["ws_s24"] >= thi_w24, 0, np.where(sigs[sp]["ws_s24"] >= tlo_w24, 1, 2)), f"q=({ql_w24:.2f},{qh_w24:.2f})"),
        ("WS_grd_s72h", lambda sp: np.where(sigs[sp]["ws_s72"] >= thi_w72, 0, np.where(sigs[sp]["ws_s72"] >= tlo_w72, 1, 2)), f"q=({ql_w72:.2f},{qh_w72:.2f})"),
        ("HYB_grd_pt_ws", hyb_fn, f"q=({ql_hyb:.2f},{qh_hyb:.2f})"),
        ("F_combo_ws", lambda sp: np.minimum(vol_cap_fn(sp), best_ws_fn(sp)), f"vol({q_v:.2f})&{best_ws_name}"),
        ("F_combo_hyb", lambda sp: np.minimum(vol_cap_fn(sp), hyb_fn(sp)), f"vol({q_v:.2f})&hyb({ql_hyb:.2f},{qh_hyb:.2f})"),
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
                    elif pname == best_ws_name:
                        val_pos_ref[mname] = m["avg_pos_pct"]
                rows.append({"family": family_name, "member": mname, "policy": pname, "split": sp, "params": pstr, **m})
                if len(agent_groups) == 1:
                    bt_store[(pname, sp)] = bt
                    if save_curves is not None:
                        save_curves[f"{family_name}__{pname}__{sp}__equity"] = bt["equity"]
                        save_curves[f"{family_name}__{pname}__{sp}__level"] = bt["level"]
                        save_curves[f"{family_name}__{pname}__{sp}__time_ns"] = bt["time_ns"]

    for mname, ags, mode in agent_groups:
        ratio = float(min(1.0, max(0.05, val_pos_ref[mname] / max(val_pos_base[mname], 1e-6))))
        scaled_cfg = EnvConfig(**{**base_cfg.__dict__, "position_frac": ratio})
        pstr = f"frac={100*ratio:.1f}%(match {best_ws_name})"
        for sp in SPLITS:
            ms, bts = run_capped_batch(ags, markets[sp], scaled_cfg, mode=mode, return_bts=True)
            m, bt = ms[0], bts[0]
            rows.append({"family": family_name, "member": mname, "policy": "A_scaled_match", "split": sp, "params": pstr, **m})
            if len(agent_groups) == 1:
                bt_store[("A_scaled_match", sp)] = bt

    boot_rows = []
    if len(agent_groups) == 1:
        boot_pairs = [
            (best_ws_name, "A_base"),
            (best_ws_name, "E_vol_gate"),
            (best_ws_name, "PT_grd_stress"),
            (best_ws_name, "A_scaled_match"),
            ("F_combo_ws", "A_base"),
            ("F_combo_ws", "E_vol_gate"),
            ("F_combo_ws", "PT_grd_stress"),
            ("F_combo_hyb", "A_base"),
            ("F_combo_hyb", "E_vol_gate"),
            ("F_combo_hyb", "PT_grd_stress"),
        ]
        for sp in ("test", "stress_bear"):
            for p_cand, p_base in boot_pairs:
                res = block_bootstrap_pvalue(bt_store[(p_cand, sp)]["returns"], bt_store[(p_base, sp)]["returns"], base_cfg.periods_per_year)
                boot_rows.append({"family": family_name, "split": sp, "cand": p_cand, "base": p_base, **res})

    return pd.DataFrame(rows), pd.DataFrame(boot_rows)


def main():
    ap = argparse.ArgumentParser(description="E30: Per-tweet vs Window-Level LLM Context Synthesis ablation")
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
    for k in ("vol_24h", "has_tweets_4h", "tail_eq_ema72h", "bear_ema72h", "ws_sr_ema72h", "ws_bs_ema72h", "ws_ns_ema72h"):
        if k not in npz["val"].files:
            raise KeyError(f"Missing {k!r} in {prep_dir}/market_val.npz — rebuild with tweets_4h_window_synth.csv")

    sigs = build_signals(npz)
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
    full_df.to_csv(out_root / "e30_window_synth_results.csv", index=False)
    boot_df = pd.concat(all_boots, ignore_index=True) if all_boots else pd.DataFrame()
    boot_df.to_csv(out_root / "e30_bootstrap_pvalues.csv", index=False)
    np.savez_compressed(out_root / "e30_curves.npz", **curves)

    print("\n=== E30 SUMMARY (PER-TWEET vs WINDOW-LEVEL LLM SYNTHESIS) ===")
    print(full_df.groupby(["family", "split", "policy"])[
        ["sharpe", "romad", "cum_return_pct", "max_drawdown_pct", "num_trades", "costs_pct", "avg_pos_pct"]
    ].mean().round(3).to_string())

    print("\n=== STATIONARY BLOCK-BOOTSTRAP P-VALUES (B=2000, BLOCK=24h) ===")
    print(boot_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
