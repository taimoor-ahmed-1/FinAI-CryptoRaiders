"""E31: Conference-Paper Benchmark Suite — Classical Quantitative Baselines + VADER (Non-LLM) vs. DeepSeek-V3 LLM.

Zero RL retraining, zero API cost (~4 min on Colab CPU).

Part A — Classical Quantitative & Supervised Baselines (NO RL, NO LLM), evaluated on the
exact same 1h 5m-bar engine & 0.24% round-trip cost (strictly train-calibrated, val-selected):
  1. Buy_and_Hold    : Passive 100% BTC benchmark
  2. VolTarget_BH    : Moreira & Muir (2017) volatility-targeted BTC on {0%, 50%, 100%} grid
  3. VolTarget_Cont  : Continuous Moreira & Muir (2017) volatility-targeted BTC (net of 0.24% cost)
  4. TSMOM_EMA       : Moskowitz, Ooi & Pedersen (2012) time-series momentum (price > causal EMA)
  5. TrailingStop_BH : Practitioner trailing stop-loss + cooldown re-entry
  6. Stage1_GRU_Rule : Direct Stage-1 dim=8 OOF GRU forecast threshold rule (NO Stage-2 RL)

Part B — Non-LLM Lexical Sentiment (VADER) vs. DeepSeek-V3 LLM (E29 Per-Tweet & E30 Window-Synth)
on frozen `A_zscore`, `A_vote`, `indiv_seeds (s0..s3)`, and `buy_and_hold`:
  - VADER_bin_tail72h : Binary 72h EMA VADER extreme negative (compound <= -0.50)
  - VADER_grd_stress  : 2-tier graded (100/50/0%) VADER composite stress (tail + bear)
  - VADER_combo_vol   : Hybrid E_vol & VADER graded stress (exact non-LLM counterpart to E29 champion)
  - Direct comparison against DS_PT_grd_stress (E29), DS_combo_grd_tb (E29 champion), and DS_WS_grd_s72h (E30).

Reports full conference risk metrics (Sharpe, Sortino, RoMaD, CumReturn, MaxDD, AnnVol, Hourly 95% CVaR,
Trades, Costs, AvgPos) + Politis & Romano (1994) stationary block-bootstrap p-values (B=2000, 24h blocks).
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


def _enrich_metrics(m: dict, bt: dict, ppy: float, avg_pos_pct: float, gate_active_pct: float = 0.0) -> dict:
    r = np.asarray(bt["returns"], dtype=np.float64)
    ann_vol = float(r.std(ddof=1) * np.sqrt(ppy) * 100.0) if len(r) > 1 else 0.0
    q05 = float(np.quantile(r, 0.05)) if len(r) > 0 else 0.0
    tail = r[r <= q05]
    cvar95 = float(-tail.mean() * 100.0) if len(tail) > 0 else 0.0
    m = dict(m)
    m["ann_vol_pct"] = ann_vol
    m["cvar95_pct"] = cvar95
    m["avg_pos_pct"] = avg_pos_pct
    m["gate_active_pct"] = gate_active_pct
    return m


def run_continuous_weights(price: np.ndarray, time_ns: np.ndarray, target_w: np.ndarray,
                           cfg: EnvConfig) -> tuple[dict, dict]:
    """Exact continuous-weight 1h backtester matching TradingEnv accounting (exec_lag=1, 0.24% RT cost)."""
    g, lag, cr = cfg.step_gap, cfg.exec_lag, cfg.cost_rate
    T = (len(price) - 1 - lag) // g
    ret = np.empty(T, dtype=np.float64)
    traded_f = np.empty(T, dtype=np.float64)
    cost_f = np.empty(T, dtype=np.float64)
    w_rec = np.empty(T, dtype=np.float64)
    bar = np.empty(T, dtype=np.int64)

    cash, units, prev_w = 1.0, 0.0, 0.0
    trades = 0
    for t in range(T):
        idx = t * g
        bar[t] = idx
        p_exec = float(price[idx + lag])
        eq_prev = cash + units * p_exec
        w_new = float(np.clip(target_w[idx], 0.0, 1.0))
        if abs(w_new - prev_w) > 1e-3:
            trades += 1
            s = np.sign(w_new * eq_prev / p_exec - units)
            target_units = w_new * (eq_prev / p_exec + cr * s * units) / (1.0 + w_new * cr * s)
            d_units = target_units - units
            traded = abs(d_units) * p_exec
            cost = traded * cr
            cash -= d_units * p_exec + cost
            units += d_units
            prev_w = w_new
        else:
            traded, cost = 0.0, 0.0
        p_next = float(price[idx + g + lag])
        eq_next = cash + units * p_next
        ret[t] = (eq_next / max(eq_prev, 1e-12)) - 1.0
        traded_f[t] = traded / max(eq_prev, 1e-12)
        cost_f[t] = cost / max(eq_prev, 1e-12)
        w_rec[t] = prev_w

    eq = np.concatenate([[1.0], np.cumprod(1.0 + ret)])
    bt = {
        "returns": ret,
        "level": np.round(w_rec * 2).astype(np.int8),
        "traded": traded_f,
        "cost": cost_f,
        "time_ns": time_ns[bar],
        "equity": eq,
    }
    m = compute_metrics(bt, cfg.periods_per_year)
    m["num_trades"] = int(trades)
    m = _enrich_metrics(m, bt, cfg.periods_per_year, float(100.0 * np.mean(w_rec)))
    return m, bt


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
        avg_pos = float(100.0 * np.mean(np.abs(lvl) / cfg.max_position * cfg.position_frac))
        g_act = float(100.0 * cap_hits[k] / max(1, T))
        m = _enrich_metrics(m, bt, cfg.periods_per_year, avg_pos, g_act)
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


def build_causal_emas(npz: dict, spans_h: tuple[int, ...]) -> dict:
    """Warm-started strictly causal price EMAs across train -> val -> test -> stress_bear."""
    order = ("train", "val", "test", "stress_bear")
    prices = [npz[sp]["midpoint"].astype(np.float64) for sp in order]
    cat = pd.Series(np.concatenate(prices))
    lens = [len(p) for p in prices]
    offsets = np.cumsum([0] + lens)
    out = {sp: {} for sp in order}
    for sh in spans_h:
        ema = cat.ewm(span=sh * 12, adjust=False).mean().to_numpy()  # 12 x 5m bars = 1h
        for i, sp in enumerate(order):
            out[sp][sh] = ema[offsets[i]:offsets[i + 1]]
    return out


def build_trailing_stop_caps(price: np.ndarray, stop_pct: float, cd_h: int, bar_minutes: int = 5) -> np.ndarray:
    """Strictly causal trailing stop-loss cap schedule (2=100% long, 0=cash)."""
    cd_bars = int(round(cd_h * 60 / bar_minutes))
    n = len(price)
    caps = np.full(n, 2, dtype=np.int64)
    in_pos = True
    peak = float(price[0])
    exit_bar = -10**9
    for i in range(n):
        p = float(price[i])
        if in_pos:
            if p > peak:
                peak = p
            if p < peak * (1.0 - stop_pct):
                in_pos = False
                exit_bar = i
        else:
            if (i - exit_bar) >= cd_bars:
                in_pos = True
                peak = p
        caps[i] = 2 if in_pos else 0
    return caps


def run_part_a_classical_baselines(npz: dict, markets: dict, gru_dir: Path, base_cfg: EnvConfig):
    """Part A: Classical Quant & Supervised Baselines (NO RL, NO LLM), all selected strictly on `val`."""
    print("\n=== PART A: CLASSICAL QUANTITATIVE & SUPERVISED BASELINES (NO RL, NO LLM) ===", flush=True)
    dev = markets["val"].device
    tr_has = npz["train"]["has_tweets_4h"] > 0.5
    tr_vol = npz["train"]["vol_24h"][tr_has].astype(np.float64)
    rows, bt_store = [], {}

    # 1. Buy & Hold
    for sp in SPLITS:
        ms, bts = run_capped_batch([], markets[sp], base_cfg, mode="buy_and_hold", return_bts=True)
        rows.append({"family": "classical", "member": "quant", "policy": "Buy_and_Hold", "split": sp, "params": "100% long", **ms[0]})
        bt_store[("Buy_and_Hold", sp)] = bts[0]

    # 2. VolTarget_BH (Moreira & Muir 2017) — discrete {0, 50, 100%} AND exact continuous
    vt_qs = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.75)
    vt_sigmas = [float(np.quantile(tr_vol, q)) for q in vt_qs]
    val_vol = np.maximum(npz["val"]["vol_24h"].astype(np.float64), 1e-8)

    # Discrete VolTarget_BH
    cols_vt = []
    for s_tgt in vt_sigmas:
        w = np.clip(s_tgt / val_vol, 0.0, 1.0)
        cols_vt.append(np.where(w >= 0.75, 2, np.where(w >= 0.25, 1, 0)))
    mv_vt = run_capped_batch([], markets["val"], base_cfg, mode="buy_and_hold",
                             cap_matrix=th.tensor(np.column_stack(cols_vt), dtype=th.long, device=dev))
    bi_vt = max(range(len(vt_qs)), key=lambda i: (mv_vt[i]["sharpe"], -mv_vt[i]["max_drawdown_pct"]))
    q_vt, s_vt = vt_qs[bi_vt], vt_sigmas[bi_vt]
    print(f"  [classical] VolTarget_BH    -> sigma=q{q_vt:.2f} ({s_vt:.5f}) | val {mv_vt[bi_vt]['sharpe']:+.3f} (MDD {mv_vt[bi_vt]['max_drawdown_pct']:.1f}%)", flush=True)
    for sp in SPLITS:
        w = np.clip(s_vt / np.maximum(npz[sp]["vol_24h"].astype(np.float64), 1e-8), 0.0, 1.0)
        cap = np.where(w >= 0.75, 2, np.where(w >= 0.25, 1, 0))
        ms, bts = run_capped_batch([], markets[sp], base_cfg, mode="buy_and_hold",
                                   cap_matrix=th.tensor(cap[:, None], dtype=th.long, device=dev), return_bts=True)
        rows.append({"family": "classical", "member": "quant", "policy": "VolTarget_BH", "split": sp, "params": f"q={q_vt:.2f}", **ms[0]})
        bt_store[("VolTarget_BH", sp)] = bts[0]

    # Continuous VolTarget_Cont (exact Moreira & Muir 2017)
    best_vtc = None
    for q, s_tgt in zip(vt_qs, vt_sigmas):
        w = np.clip(s_tgt / val_vol, 0.0, 1.0)
        m, _ = run_continuous_weights(npz["val"]["midpoint"].astype(np.float64), npz["val"]["time_ns"], w, base_cfg)
        sc = (m["sharpe"], -m["max_drawdown_pct"])
        if best_vtc is None or sc > best_vtc[0]:
            best_vtc = (sc, q, s_tgt, m)
    _, q_vtc, s_vtc, m_vtc_val = best_vtc
    print(f"  [classical] VolTarget_Cont  -> sigma=q{q_vtc:.2f} ({s_vtc:.5f}) | val {m_vtc_val['sharpe']:+.3f} (MDD {m_vtc_val['max_drawdown_pct']:.1f}%)", flush=True)
    for sp in SPLITS:
        w = np.clip(s_vtc / np.maximum(npz[sp]["vol_24h"].astype(np.float64), 1e-8), 0.0, 1.0)
        m, bt = run_continuous_weights(npz[sp]["midpoint"].astype(np.float64), npz[sp]["time_ns"], w, base_cfg)
        rows.append({"family": "classical", "member": "quant", "policy": "VolTarget_Cont", "split": sp, "params": f"q={q_vtc:.2f}", **m})
        bt_store[("VolTarget_Cont", sp)] = bt

    # 3. TSMOM_EMA (Moskowitz, Ooi & Pedersen 2012) — causal EMA trend filter
    spans_h = (24, 48, 72, 168, 336, 720)
    emas = build_causal_emas(npz, spans_h)
    val_p = npz["val"]["midpoint"].astype(np.float64)
    cols_ts = [np.where(val_p > emas["val"][sh], 2, 0) for sh in spans_h]
    mv_ts = run_capped_batch([], markets["val"], base_cfg, mode="buy_and_hold",
                             cap_matrix=th.tensor(np.column_stack(cols_ts), dtype=th.long, device=dev))
    bi_ts = max(range(len(spans_h)), key=lambda i: (mv_ts[i]["sharpe"], -mv_ts[i]["max_drawdown_pct"]))
    best_sh = spans_h[bi_ts]
    print(f"  [classical] TSMOM_EMA       -> span={best_sh}h ({best_sh/24:.0f}d) | val {mv_ts[bi_ts]['sharpe']:+.3f} (MDD {mv_ts[bi_ts]['max_drawdown_pct']:.1f}%)", flush=True)
    for sp in SPLITS:
        cap = np.where(npz[sp]["midpoint"].astype(np.float64) > emas[sp][best_sh], 2, 0)
        ms, bts = run_capped_batch([], markets[sp], base_cfg, mode="buy_and_hold",
                                   cap_matrix=th.tensor(cap[:, None], dtype=th.long, device=dev), return_bts=True)
        rows.append({"family": "classical", "member": "quant", "policy": "TSMOM_EMA", "split": sp, "params": f"ema={best_sh}h", **ms[0]})
        bt_store[("TSMOM_EMA", sp)] = bts[0]

    # 4. TrailingStop_BH (practitioner trailing stop-loss + cooldown)
    ts_grid = [(st, cd) for st in (0.03, 0.05, 0.08, 0.10, 0.15) for cd in (24, 72, 168)]
    cols_sl = [build_trailing_stop_caps(val_p, st, cd) for st, cd in ts_grid]
    mv_sl = run_capped_batch([], markets["val"], base_cfg, mode="buy_and_hold",
                             cap_matrix=th.tensor(np.column_stack(cols_sl), dtype=th.long, device=dev))
    bi_sl = max(range(len(ts_grid)), key=lambda i: (mv_sl[i]["sharpe"], -mv_sl[i]["max_drawdown_pct"]))
    st_b, cd_b = ts_grid[bi_sl]
    print(f"  [classical] TrailingStop_BH -> stop={100*st_b:.0f}%,cd={cd_b}h | val {mv_sl[bi_sl]['sharpe']:+.3f} (MDD {mv_sl[bi_sl]['max_drawdown_pct']:.1f}%)", flush=True)
    for sp in SPLITS:
        cap = build_trailing_stop_caps(npz[sp]["midpoint"].astype(np.float64), st_b, cd_b)
        ms, bts = run_capped_batch([], markets[sp], base_cfg, mode="buy_and_hold",
                                   cap_matrix=th.tensor(cap[:, None], dtype=th.long, device=dev), return_bts=True)
        rows.append({"family": "classical", "member": "quant", "policy": "TrailingStop_BH", "split": sp, "params": f"stop={100*st_b:.0f}%,cd={cd_b}h", **ms[0]})
        bt_store[("TrailingStop_BH", sp)] = bts[0]

    # 5. Stage1_GRU_Rule (Direct Stage-1 supervised forecast threshold rule — NO Stage-2 RL)
    tr_f = np.load(gru_dir / "factors_train.npy").astype(np.float64)
    val_f = np.load(gru_dir / "factors_val.npy").astype(np.float64)
    tr_score = tr_f.mean(axis=1)
    val_score = val_f.mean(axis=1)
    gru_qs = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)
    gru_thrs = [float(np.quantile(tr_score, q)) for q in gru_qs]
    cols_gr = [np.where(val_score > thr, 2, 0) for thr in gru_thrs]
    mv_gr = run_capped_batch([], markets["val"], base_cfg, mode="buy_and_hold",
                             cap_matrix=th.tensor(np.column_stack(cols_gr), dtype=th.long, device=dev))
    bi_gr = max(range(len(gru_qs)), key=lambda i: (mv_gr[i]["sharpe"], -mv_gr[i]["max_drawdown_pct"]))
    q_gr, thr_gr = gru_qs[bi_gr], gru_thrs[bi_gr]
    print(f"  [classical] Stage1_GRU_Rule -> mean_f>q{q_gr:.2f} | val {mv_gr[bi_gr]['sharpe']:+.3f} (MDD {mv_gr[bi_gr]['max_drawdown_pct']:.1f}%)", flush=True)
    for sp in SPLITS:
        sc = np.load(gru_dir / f"factors_{sp}.npy").astype(np.float64).mean(axis=1)
        cap = np.where(sc > thr_gr, 2, 0)
        ms, bts = run_capped_batch([], markets[sp], base_cfg, mode="buy_and_hold",
                                   cap_matrix=th.tensor(cap[:, None], dtype=th.long, device=dev), return_bts=True)
        rows.append({"family": "classical", "member": "quant", "policy": "Stage1_GRU_Rule", "split": sp, "params": f"q={q_gr:.2f}", **ms[0]})
        bt_store[("Stage1_GRU_Rule", sp)] = bts[0]

    return pd.DataFrame(rows), bt_store


def build_nlp_signals(npz: dict) -> dict:
    tr_has = npz["train"]["has_tweets_4h"] > 0.5
    cols = (
        "vader_tail_ema72h", "vader_bear_ema72h",
        "tail_eq_ema72h", "bear_ema72h",
        "ws_sr_ema72h", "ws_bs_ema72h", "ws_ns_ema72h",
    )
    stats = {c: (float(npz["train"][c][tr_has].mean()), float(npz["train"][c][tr_has].std() + 1e-8)) for c in cols}
    out = {}
    for sp in ("train",) + SPLITS:
        m = npz[sp]
        z = {c: (m[c].astype(np.float64) - stats[c][0]) / stats[c][1] for c in cols}
        out[sp] = {
            "vol_24h": m["vol_24h"].astype(np.float64),
            "vader_tail72": m["vader_tail_ema72h"].astype(np.float64),
            "vader_stress": 0.5 * z["vader_tail_ema72h"] + 0.5 * z["vader_bear_ema72h"],
            "ds_pt_stress": 0.5 * z["tail_eq_ema72h"] + 0.5 * z["bear_ema72h"],
            "ds_ws_stress": 0.5 * z["ws_sr_ema72h"] + 0.5 * z["ws_bs_ema72h"] - 0.25 * z["ws_ns_ema72h"],
            "has_tweets_4h": m["has_tweets_4h"],
        }
    return out


def evaluate_nlp_family(family_name: str, agent_groups: list, markets: dict,
                        sigs: dict, base_cfg: EnvConfig, classical_bts: dict):
    tr_has = sigs["train"]["has_tweets_4h"] > 0.5
    dev = markets["val"].device
    rows, bt_store = [], {}

    def _sel_bin(key):
        grid = [(q, cap) for q in QS_BIN for cap in (0, 1)]
        thrs = [float(np.quantile(sigs["train"][key][tr_has], q)) for q, _ in grid]
        vs = sigs["val"][key]
        cmat = th.tensor(np.column_stack([np.where(vs > t, c, 2) for t, (_, c) in zip(thrs, grid)]), dtype=th.long, device=dev)
        mv = [run_capped_batch(ags, markets["val"], base_cfg, mode=mode, cap_matrix=cmat) for _, ags, mode in agent_groups]
        bi = max(range(len(grid)), key=lambda i: (float(np.mean([x[i]["sharpe"] for x in mv])), -float(np.mean([x[i]["max_drawdown_pct"] for x in mv]))))
        return grid[bi][0], thrs[bi], grid[bi][1]

    def _sel_grd(key):
        grid = [(ql, qh) for ql in Q_LO_GRID for qh in Q_HI_GRID if ql < qh]
        pairs = [(float(np.quantile(sigs["train"][key][tr_has], ql)), float(np.quantile(sigs["train"][key][tr_has], qh))) for ql, qh in grid]
        vs = sigs["val"][key]
        cmat = th.tensor(np.column_stack([np.where(vs >= th, 0, np.where(vs >= tl, 1, 2)) for tl, th in pairs]), dtype=th.long, device=dev)
        mv = [run_capped_batch(ags, markets["val"], base_cfg, mode=mode, cap_matrix=cmat) for _, ags, mode in agent_groups]
        bi = max(range(len(grid)), key=lambda i: (float(np.mean([x[i]["sharpe"] for x in mv])), -float(np.mean([x[i]["max_drawdown_pct"] for x in mv]))))
        return grid[bi][0], grid[bi][1], pairs[bi][0], pairs[bi][1]

    q_v, thr_v, cap_v = _sel_bin("vol_24h")
    q_vb, thr_vb, cap_vb = _sel_bin("vader_tail72")
    ql_vs, qh_vs, tl_vs, th_vs = _sel_grd("vader_stress")
    ql_ds, qh_ds, tl_ds, th_ds = _sel_grd("ds_pt_stress")
    ql_ws, qh_ws, tl_ws, th_ws = _sel_grd("ds_ws_stress")

    vol_fn = lambda sp: np.where(sigs[sp]["vol_24h"] > thr_v, cap_v, 2)
    vad_fn = lambda sp: np.where(sigs[sp]["vader_stress"] >= th_vs, 0, np.where(sigs[sp]["vader_stress"] >= tl_vs, 1, 2))
    ds_fn  = lambda sp: np.where(sigs[sp]["ds_pt_stress"] >= th_ds, 0, np.where(sigs[sp]["ds_pt_stress"] >= tl_ds, 1, 2))
    ws_fn  = lambda sp: np.where(sigs[sp]["ds_ws_stress"] >= th_ws, 0, np.where(sigs[sp]["ds_ws_stress"] >= tl_ws, 1, 2))

    policies = [
        ("A_base", None, "none"),
        ("E_vol_gate", vol_fn, f"q={q_v:.2f},cap={50*cap_v}%"),
        ("VADER_bin_tail72", lambda sp: np.where(sigs[sp]["vader_tail72"] > thr_vb, cap_vb, 2), f"q={q_vb:.2f},cap={50*cap_vb}%"),
        ("VADER_grd_stress", vad_fn, f"q=({ql_vs:.2f},{qh_vs:.2f})"),
        ("VADER_combo_vol", lambda sp: np.minimum(vol_fn(sp), vad_fn(sp)), f"vol({q_v:.2f})&vad({ql_vs:.2f},{qh_vs:.2f})"),
        ("DS_PT_grd_stress", ds_fn, f"q=({ql_ds:.2f},{qh_ds:.2f})"),
        ("DS_combo_grd_tb", lambda sp: np.minimum(vol_fn(sp), ds_fn(sp)), f"vol({q_v:.2f})&ds({ql_ds:.2f},{qh_ds:.2f})"),
        ("DS_WS_grd_s72h", ws_fn, f"q=({ql_ws:.2f},{qh_ws:.2f})"),
    ]

    for pname, cap_fn, pstr in policies:
        for sp in SPLITS:
            cmat = None if cap_fn is None else th.tensor(cap_fn(sp)[:, None], dtype=th.long, device=dev)
            for mname, ags, mode in agent_groups:
                ms, bts = run_capped_batch(ags, markets[sp], base_cfg, mode=mode, cap_matrix=cmat, return_bts=True)
                rows.append({"family": family_name, "member": mname, "policy": pname, "split": sp, "params": pstr, **ms[0]})
                if len(agent_groups) == 1:
                    bt_store[(pname, sp)] = bts[0]

    # Bootstrap DeepSeek-V3 champions against VADER AND all Classical Quant Baselines!
    boot_rows = []
    if len(agent_groups) == 1:
        cands = ("DS_combo_grd_tb", "DS_PT_grd_stress")
        local_bases = ("VADER_grd_stress", "VADER_combo_vol", "E_vol_gate")
        quant_bases = ("Buy_and_Hold", "VolTarget_BH", "VolTarget_Cont", "TSMOM_EMA", "TrailingStop_BH", "Stage1_GRU_Rule")
        for sp in ("test", "stress_bear"):
            for cand in cands:
                for base in local_bases:
                    res = block_bootstrap_pvalue(bt_store[(cand, sp)]["returns"], bt_store[(base, sp)]["returns"], base_cfg.periods_per_year)
                    boot_rows.append({"family": family_name, "split": sp, "cand": cand, "base": base, **res})
                for qbase in quant_bases:
                    res = block_bootstrap_pvalue(bt_store[(cand, sp)]["returns"], classical_bts[(qbase, sp)]["returns"], base_cfg.periods_per_year)
                    boot_rows.append({"family": family_name, "split": sp, "cand": cand, "base": qbase, **res})

    return pd.DataFrame(rows), pd.DataFrame(boot_rows)


def main():
    ap = argparse.ArgumentParser(description="E31: Classical quant baselines + VADER vs DeepSeek-V3")
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--e25-dir", required=True)
    ap.add_argument("--gru-dir", default="")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--local-only", action="store_true", help="Run Part A (classical quant) + Buy&Hold VADER vs DeepSeek locally")
    args = ap.parse_args()

    prep_dir = Path(args.prepared)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    e25_root = Path(args.e25_dir)
    gru_dir = Path(args.gru_dir) if args.gru_dir else (e25_root / "gru_5m_dim8_oof_s0")
    dev = seeding.pick_device(args.device)

    npz = {sp: np.load(prep_dir / f"market_{sp}.npz") for sp in ("train",) + SPLITS}
    for k in ("vol_24h", "has_tweets_4h", "vader_tail_ema72h", "vader_bear_ema72h", "tail_eq_ema72h", "bear_ema72h", "ws_sr_ema72h"):
        if k not in npz["val"].files:
            raise KeyError(f"Missing {k!r} in {prep_dir}/market_val.npz — rebuild with tweets_4h_all_signals.csv")

    base_cfg = EnvConfig(
        state="A", factor_dim=8, bar_minutes=5, step_gap=12,
        allow_short=False, max_position=2, holding_norm_bars=288,
        reward="drawdown_penalized", reward_scale=100.0, reward_kwargs={"lam": 0.5},
    )
    markets = {sp: Market(prep_dir, gru_dir, sp, base_cfg, dev) for sp in SPLITS}
    keep_cols = [
        "family", "member", "policy", "split", "params",
        "sharpe", "sortino", "romad", "cum_return_pct", "max_drawdown_pct",
        "ann_vol_pct", "cvar95_pct", "num_trades", "costs_pct", "avg_pos_pct",
    ]

    df_cls, classical_bts = run_part_a_classical_baselines(npz, markets, gru_dir, base_cfg)
    df_cls = df_cls[keep_cols]
    df_cls.to_csv(out_root / "e31_classical_baselines.csv", index=False)

    sigs = build_nlp_signals(npz)
    all_dfs, all_boots = [df_cls], []

    if not args.local_only:
        bh_val_sh = float(df_cls[(df_cls["policy"] == "Buy_and_Hold") & (df_cls["split"] == "val")]["sharpe"].iloc[0])
        agents, kept = [], []
        for s in range(5):
            rdir = e25_root / "rl" / "models" / "e25_1h_dd" / f"ddqn_A_drawdown_penalized_long_cash_g2_s{s}"
            if not (rdir / "metrics.json").exists():
                continue
            row = json.loads((rdir / "metrics.json").read_text())["row"]
            if float(row["val_sharpe"]) > bh_val_sh:
                _, ag, _, _, _ = load_saved(rdir, device=str(dev), use_fallback=False)
                ag.q.eval()
                agents.append((f"s{s}", ag))
                kept.append(s)
        print(f"\nLoaded {len(agents)} active Arm A seeds: {kept}", flush=True)
        ag_list = [ag for _, ag in agents]

        for fname, groups in [
            ("A_zscore", [("zscore", ag_list, "zscore")]),
            ("A_vote", [("vote", ag_list, "vote")]),
            ("indiv_seeds", [(name, [ag], "single") for name, ag in agents]),
        ]:
            print(f"\n=== PART B FAMILY: {fname} (VADER vs DeepSeek-V3) ===", flush=True)
            df, bdf = evaluate_nlp_family(fname, groups, markets, sigs, base_cfg, classical_bts)
            all_dfs.append(df[keep_cols])
            if len(bdf):
                all_boots.append(bdf)

    print("\n=== PART B FAMILY: buy_and_hold (VADER vs DeepSeek-V3) ===", flush=True)
    df_bh, bdf_bh = evaluate_nlp_family("buy_and_hold", [("bh", [], "buy_and_hold")], markets, sigs, base_cfg, classical_bts)
    all_dfs.append(df_bh[keep_cols])
    if len(bdf_bh):
        all_boots.append(bdf_bh)

    full_df = pd.concat(all_dfs, ignore_index=True)
    full_df.to_csv(out_root / "e31_all_results.csv", index=False)
    boot_df = pd.concat(all_boots, ignore_index=True) if all_boots else pd.DataFrame()
    boot_df.to_csv(out_root / "e31_bootstrap_pvalues.csv", index=False)

    print("\n=== PART A: CLASSICAL QUANT & SUPERVISED BASELINES ===")
    print(df_cls[["split", "policy", "params", "sharpe", "sortino", "romad", "cum_return_pct", "max_drawdown_pct", "cvar95_pct", "num_trades", "avg_pos_pct"]].round(3).to_string(index=False))

    print("\n=== PART B: VADER (NON-LLM) vs DEEPSEEK-V3 LLM ===")
    print(full_df[full_df["family"] != "classical"].groupby(["family", "split", "policy"])[
        ["sharpe", "sortino", "romad", "cum_return_pct", "max_drawdown_pct", "cvar95_pct", "num_trades", "avg_pos_pct"]
    ].mean().round(3).to_string())

    print("\n=== STATIONARY BLOCK-BOOTSTRAP P-VALUES (B=2000, BLOCK=24h) ===")
    print(boot_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
