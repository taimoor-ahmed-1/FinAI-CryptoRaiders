"""E28c: Schmitt-Trigger Hysteresis & Cooldown Refinement for Denoised v2 LLM Risk Gate
+ Stationary Block-Bootstrap Significance Tests + Equity Curve Export.

Zero RL retraining (runs in ~2-3 minutes on CPU using frozen E25/E26 `1h_dd` checkpoints).

Motivation:
  In E28b, `F_llm_v2_eq72h` (spam-filtered + causal 72h EMA of tail risk >= 4) slashed
  bear-market drawdowns by 85-90% (46.6% -> 5.2% on `A_zscore`, 36.0% -> 3.6% on `s0-s3`,
  46.6% -> 11.0% on Buy & Hold) and lifted `A_zscore` test Sharpe to +0.61 (+4.1% ret).
  However, a sharp single threshold still triggered 48-154 trades from minor oscillations
  around `thr`.

This script tests strictly causal Schmitt-trigger hysteresis + cooldown:
  - Enter risk-off when `sig[t] > thr_on` (using E28b's exact `train`-calibrated, `val`-selected `thr_on`).
  - Stay risk-off until BOTH `sig[t] < hyst * thr_on` AND `bars_in_risk_off >= cooldown_bars`.
  - Evaluates a compact grid `hyst in {1.00, 0.90, 0.85, 0.80}` x `cooldown_h in {0, 12, 24}`
    strictly on `val` (single vectorized parallel pass per family), then evaluates the frozen
    winner + fixed principled presets (`hyst=0.90/0.85`, `cd=0/24h`) once on `test` & `stress_bear`.
  - Computes Politis & Romano (1994) stationary block-bootstrap p-values (B=2000, block=24h)
    and saves equity/drawdown curves (`e28c_curves.npz`) for publication figures.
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
QS = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
HYST_GRID = (1.00, 0.95, 0.90, 0.85)
COOLDOWN_H_GRID = (0, 12, 24)


def build_hysteresis_gate(sig: np.ndarray, thr_on: float, hyst: float = 1.0,
                          cooldown_h: int = 0, bar_minutes: int = 5) -> np.ndarray:
    """Strictly causal Schmitt-trigger risk-off mask on 5m bars.

    Enters risk-off when `sig[i] > thr_on`.
    Exits risk-off only when `sig[i] < hyst * thr_on` AND at least `cooldown_bars`
    have elapsed since entering risk-off.
    """
    thr_off = thr_on * hyst
    cd_bars = int(round(cooldown_h * 60 / bar_minutes))
    n = len(sig)
    out = np.zeros(n, dtype=bool)
    active = False
    entered_at = -10**9
    for i in range(n):
        x = float(sig[i])
        if not active:
            if x > thr_on:
                active = True
                entered_at = i
        else:
            if x < thr_off and (i - entered_at) >= cd_bars:
                active = False
        out[i] = active
    return out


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
def run_gated_batch(agents, market: Market, cfg: EnvConfig, mode: str,
                    gate_matrix: th.Tensor | None = None,
                    cap_levels: th.Tensor | None = None,
                    return_bts: bool = False):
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
            trig = gate_matrix[idx0]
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
        m["gate_active_pct"] = float(100.0 * gate_hits[k] / max(1, T))
        mets.append(m)
        if return_bts:
            bts.append(bt)
    return (mets, bts) if return_bts else mets


def block_bootstrap_pvalue(r_cand: np.ndarray, r_base: np.ndarray, ppy: float,
                           n_boot: int = 2000, mean_block: int = 24, seed: int = 42) -> dict:
    """Politis & Romano (1994) stationary block bootstrap comparing `r_cand` vs `r_base`.

    Returns observed diffs and one-sided p-values:
      - p_sharpe: P(boot d_sharpe <= 0)   (small = cand significantly higher Sharpe)
      - p_ret:    P(boot d_ret <= 0)      (small = cand significantly higher return)
      - p_mdd:    P(boot d_mdd >= 0)      (small = cand significantly lower drawdown)
    """
    rng = np.random.default_rng(seed)
    T = min(len(r_cand), len(r_base))
    rc, rb = r_cand[:T], r_base[:T]
    ann = np.sqrt(ppy)

    def _stats(r):
        sd = r.std(ddof=1)
        sh = float(r.mean() / sd * ann) if sd > 1e-12 else 0.0
        eq = np.concatenate([[1.0], np.cumprod(1.0 + r)])
        ret = 100.0 * (eq[-1] - 1.0)
        mdd = 100.0 * max_drawdown(eq)
        return sh, ret, mdd

    sh_c, ret_c, mdd_c = _stats(rc)
    sh_b, ret_b, mdd_b = _stats(rb)
    obs_dsh, obs_dret, obs_dmdd = sh_c - sh_b, ret_c - ret_b, mdd_c - mdd_b

    p_new = 1.0 / max(1, mean_block)
    d_sh = np.empty(n_boot)
    d_ret = np.empty(n_boot)
    d_mdd = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.empty(T, dtype=np.int64)
        idx[0] = rng.integers(0, T)
        jumps = rng.random(T) < p_new
        starts = rng.integers(0, T, size=T)
        for t in range(1, T):
            idx[t] = starts[t] if jumps[t] else (idx[t - 1] + 1) % T
        s1, rt1, m1 = _stats(rc[idx])
        s0, rt0, m0 = _stats(rb[idx])
        d_sh[b] = s1 - s0
        d_ret[b] = rt1 - rt0
        d_mdd[b] = m1 - m0

    return {
        "d_sharpe": obs_dsh,
        "p_sharpe": float(np.mean(d_sh <= 0.0)),
        "d_ret_pct": obs_dret,
        "p_ret": float(np.mean(d_ret <= 0.0)),
        "d_mdd_pp": obs_dmdd,
        "p_mdd": float(np.mean(d_mdd >= 0.0)),
    }


def evaluate_hysteresis_family(family_name: str, agent_groups: list, markets: dict,
                               npz: dict, base_cfg: EnvConfig,
                               save_curves: dict | None = None):
    """Run E28b's val-selected `eq72h` and `E_vol` thresholds, then test Schmitt-trigger
    hysteresis + cooldown on `eq72h` and `combo(vol | eq72h)` strictly on `val`."""
    tr_has_tw = npz["train"]["has_tweets_4h"] > 0.5
    dev = markets["val"].device
    rows = []

    # Step 1: Select base (q, cap) for E_vol_gate and F_llm_v2_eq72h identically to E28b (no hysteresis)
    base_grid = [(q, cap) for q in QS for cap in (0, 1)]
    cap_vec = th.tensor([cap for _, cap in base_grid], dtype=th.long, device=dev)

    def _select_base_thr(sig_key):
        tr_dist = npz["train"][sig_key][tr_has_tw]
        thrs = [float(np.quantile(tr_dist, q)) for q, _ in base_grid]
        vmat = th.tensor(np.column_stack([npz["val"][sig_key] > thr for thr in thrs]), dtype=th.bool, device=dev)
        m_val = [run_gated_batch(ags, markets["val"], base_cfg, mode=mode, gate_matrix=vmat, cap_levels=cap_vec)
                 for _, ags, mode in agent_groups]
        best_i, best_sc = None, None
        for i in range(len(base_grid)):
            sc = (float(np.mean([mv[i]["sharpe"] for mv in m_val])), -float(np.mean([mv[i]["max_drawdown_pct"] for mv in m_val])))
            if best_sc is None or sc > best_sc:
                best_sc, best_i = sc, i
        return base_grid[best_i][0], thrs[best_i], base_grid[best_i][1]

    q_vol, thr_vol, cap_vol = _select_base_thr("vol_24h")
    q_llm, thr_llm, cap_llm = _select_base_thr("tail_eq_ema72h")
    print(f"  [{family_name}] base thresholds -> E_vol(q={q_vol:.2f},cap={50*cap_vol}%) | eq72h(q={q_llm:.2f},cap={50*cap_llm}%,thr={thr_llm:.5f})", flush=True)

    # Step 2: Vectorized validation grid over (hyst, cooldown_h) on F_llm_v2_eq72h (12 configs in 1 pass!)
    hc_grid = [(h, cd) for h in HYST_GRID for cd in COOLDOWN_H_GRID]
    val_masks = [build_hysteresis_gate(npz["val"]["tail_eq_ema72h"], thr_llm, h, cd, base_cfg.bar_minutes)
                 for h, cd in hc_grid]
    val_mat = th.tensor(np.column_stack(val_masks), dtype=th.bool, device=dev)
    cap_hc = th.full((len(hc_grid),), cap_llm, dtype=th.long, device=dev)
    m_val_hc = [run_gated_batch(ags, markets["val"], base_cfg, mode=mode, gate_matrix=val_mat, cap_levels=cap_hc)
                for _, ags, mode in agent_groups]

    best_i, best_sc = None, None
    for i, (h, cd) in enumerate(hc_grid):
        mean_sh = float(np.mean([mv[i]["sharpe"] for mv in m_val_hc]))
        mean_mdd = float(np.mean([mv[i]["max_drawdown_pct"] for mv in m_val_hc]))
        mean_tr = float(np.mean([mv[i]["num_trades"] for mv in m_val_hc]))
        # Maximize val Sharpe (tie-break lower MDD, then fewer trades)
        sc = (round(mean_sh, 4), -round(mean_mdd, 4), -mean_tr)
        if best_sc is None or sc > best_sc:
            best_sc, best_i = sc, i
    best_h, best_cd = hc_grid[best_i]
    print(f"  [{family_name}] val-selected hysteresis -> hyst={best_h:.2f}, cd={best_cd}h | val Sharpe {best_sc[0]:+.3f}, MDD {-best_sc[1]:.2f}%, trades {-best_sc[2]:.1f}", flush=True)

    # Step 3: Evaluate clean comparison set once across val / test / stress_bear
    # Includes: A_base, E_vol_gate, F_eq72h_raw (h=1.0,cd=0), fixed presets (h=0.90/cd=0, h=0.85/cd=24),
    #           F_eq72h_hyst_val (val-selected), F_combo_hyst (vol | eq72h_hyst_val), and true A_scaled_match
    policies_to_eval = [
        ("A_base", None, 0, "none"),
        ("E_vol_gate", lambda sp: npz[sp]["vol_24h"] > thr_vol, cap_vol, f"q={q_vol:.2f},cap={50*cap_vol}%"),
        ("F_eq72h_nohyst", lambda sp: build_hysteresis_gate(npz[sp]["tail_eq_ema72h"], thr_llm, 1.00, 0), cap_llm, f"q={q_llm:.2f},h=1.00,cd=0h"),
        ("F_eq72h_h100_cd24", lambda sp: build_hysteresis_gate(npz[sp]["tail_eq_ema72h"], thr_llm, 1.00, 24), cap_llm, f"q={q_llm:.2f},h=1.00,cd=24h"),
        ("F_eq72h_h95_cd12", lambda sp: build_hysteresis_gate(npz[sp]["tail_eq_ema72h"], thr_llm, 0.95, 12), cap_llm, f"q={q_llm:.2f},h=0.95,cd=12h"),
        ("F_eq72h_h90_cd0", lambda sp: build_hysteresis_gate(npz[sp]["tail_eq_ema72h"], thr_llm, 0.90, 0), cap_llm, f"q={q_llm:.2f},h=0.90,cd=0h"),
        ("F_eq72h_h85_cd24", lambda sp: build_hysteresis_gate(npz[sp]["tail_eq_ema72h"], thr_llm, 0.85, 24), cap_llm, f"q={q_llm:.2f},h=0.85,cd=24h"),
        ("F_eq72h_hyst_val", lambda sp: build_hysteresis_gate(npz[sp]["tail_eq_ema72h"], thr_llm, best_h, best_cd), cap_llm, f"q={q_llm:.2f},h={best_h:.2f},cd={best_cd}h"),
        ("F_combo_hyst_val", lambda sp: (npz[sp]["vol_24h"] > thr_vol) | build_hysteresis_gate(npz[sp]["tail_eq_ema72h"], thr_llm, best_h, best_cd), min(cap_vol, cap_llm), f"vol({q_vol:.2f})|h={best_h:.2f},cd={best_cd}h"),
    ]

    # Track backtests for bootstrap & curve export (for single-member families)
    bt_store = {}
    val_pos_base, val_pos_hyst = {}, {}

    for pname, mask_fn, cap, pstr in policies_to_eval:
        cap_t = th.tensor([cap], dtype=th.long, device=dev)
        for sp in SPLITS:
            gmat = None if mask_fn is None else th.tensor(mask_fn(sp)[:, None], dtype=th.bool, device=dev)
            for mname, ags, mode in agent_groups:
                ms, bts = run_gated_batch(ags, markets[sp], base_cfg, mode=mode,
                                          gate_matrix=gmat, cap_levels=cap_t, return_bts=True)
                m, bt = ms[0], bts[0]
                if sp == "val":
                    if pname == "A_base":
                        val_pos_base[mname] = m["avg_pos_pct"]
                    elif pname == "F_eq72h_hyst_val":
                        val_pos_hyst[mname] = m["avg_pos_pct"]
                rows.append({"family": family_name, "member": mname, "policy": pname, "split": sp, "params": pstr, **m})
                if len(agent_groups) == 1:
                    bt_store[(pname, sp)] = bt
                    if save_curves is not None:
                        save_curves[f"{family_name}__{pname}__{sp}__equity"] = bt["equity"]
                        save_curves[f"{family_name}__{pname}__{sp}__level"] = bt["level"]
                        save_curves[f"{family_name}__{pname}__{sp}__time_ns"] = bt["time_ns"]

    # True mean-position-weight-matched constant scaling control (matches F_eq72h_hyst_val on val)
    for mname, ags, mode in agent_groups:
        ratio = float(min(1.0, max(0.05, val_pos_hyst[mname] / max(val_pos_base[mname], 1e-6))))
        scaled_cfg = EnvConfig(**{**base_cfg.__dict__, "position_frac": ratio})
        pstr = f"frac={100*ratio:.1f}%(match hyst_val)"
        for sp in SPLITS:
            ms, bts = run_gated_batch(ags, markets[sp], scaled_cfg, mode=mode, return_bts=True)
            m, bt = ms[0], bts[0]
            rows.append({"family": family_name, "member": mname, "policy": "A_scaled_match", "split": sp, "params": pstr, **m})
            if len(agent_groups) == 1:
                bt_store[("A_scaled_match", sp)] = bt
                if save_curves is not None:
                    save_curves[f"{family_name}__A_scaled_match__{sp}__equity"] = bt["equity"]

    # Stationary block-bootstrap significance tests (for single-member families: A_zscore, A_vote, buy_and_hold)
    boot_rows = []
    if len(agent_groups) == 1:
        boot_pairs = [
            ("F_eq72h_hyst_val", "A_base"),
            ("F_eq72h_hyst_val", "E_vol_gate"),
            ("F_eq72h_hyst_val", "A_scaled_match"),
            ("F_eq72h_hyst_val", "F_eq72h_nohyst"),
            ("F_combo_hyst_val", "A_base"),
            ("F_combo_hyst_val", "E_vol_gate"),
            ("F_combo_hyst_val", "A_scaled_match"),
        ]
        for sp in ("test", "stress_bear"):
            for p_cand, p_base in boot_pairs:
                res = block_bootstrap_pvalue(
                    bt_store[(p_cand, sp)]["returns"],
                    bt_store[(p_base, sp)]["returns"],
                    base_cfg.periods_per_year,
                )
                boot_rows.append({"family": family_name, "split": sp, "cand": p_cand, "base": p_base, **res})

    return pd.DataFrame(rows), pd.DataFrame(boot_rows)


def main():
    ap = argparse.ArgumentParser(description="E28c: Schmitt-trigger hysteresis & cooldown + bootstrap significance")
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--e25-dir", required=True)
    ap.add_argument("--gru-dir", default="")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--bh-only", action="store_true", help="Run deterministic Buy & Hold family only (fast local test)")
    args = ap.parse_args()

    prep_dir = Path(args.prepared)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    e25_root = Path(args.e25_dir)
    gru_dir = Path(args.gru_dir) if args.gru_dir else (e25_root / "gru_5m_dim8_oof_s0")
    dev = seeding.pick_device(args.device)

    npz = {sp: np.load(prep_dir / f"market_{sp}.npz") for sp in ("train",) + SPLITS}
    for k in ("vol_24h", "has_tweets_4h", "tail_eq_ema72h"):
        if k not in npz["val"].files:
            raise KeyError(f"Missing {k!r} in {prep_dir}/market_val.npz — rebuild with tweets_4h_signals_v2.csv")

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
        bh_val_sharpe = float(run_gated_batch([], markets["val"], base_cfg, mode="buy_and_hold")[0]["sharpe"])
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
            df, bdf = evaluate_hysteresis_family(fname, groups, markets, npz, base_cfg, save_curves=cdict)
            all_dfs.append(df[keep_cols])
            if len(bdf):
                all_boots.append(bdf)

    print("\n=== FAMILY: buy_and_hold ===", flush=True)
    df_bh, bdf_bh = evaluate_hysteresis_family("buy_and_hold", [("bh", [], "buy_and_hold")], markets, npz, base_cfg, save_curves=curves)
    all_dfs.append(df_bh[keep_cols])
    if len(bdf_bh):
        all_boots.append(bdf_bh)

    full_df = pd.concat(all_dfs, ignore_index=True)
    full_df.to_csv(out_root / "e28c_hysteresis_results.csv", index=False)
    boot_df = pd.concat(all_boots, ignore_index=True) if all_boots else pd.DataFrame()
    boot_df.to_csv(out_root / "e28c_bootstrap_pvalues.csv", index=False)
    np.savez_compressed(out_root / "e28c_curves.npz", **curves)

    print("\n=== E28c SUMMARY (BY FAMILY x SPLIT x POLICY) ===")
    summ = full_df.groupby(["family", "split", "policy"])[
        ["sharpe", "romad", "cum_return_pct", "max_drawdown_pct", "num_trades", "costs_pct", "avg_pos_pct"]
    ].mean()
    print(summ.round(3).to_string())

    print("\n=== STATIONARY BLOCK-BOOTSTRAP SIGNIFICANCE (B=2000, BLOCK=24h; p < 0.05 = SIGNIFICANT) ===")
    print(boot_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
