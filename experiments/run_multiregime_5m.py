"""E25: Multi-regime 5-minute pipeline (2020-2025 train, 2025 val) — 8-dim OOF GRU + Long-or-Cash DDQN.

Stage 1: Train 8-dim bottleneck OOF GRU (4 expanding folds, 288-bar purge, seq_len=512 = 42.7h)
         on 12 scale-invariant targets (8 log-return horizons + 4 forward realized-volatility horizons).
Stage 2: Train Long-or-Cash graded-sizing DDQN (allow_short=False, max_position=2 -> 0% / 50% / 100%)
         at 4-hour (step_gap=48) and 1-hour (step_gap=12) decisions with log_return and
         drawdown_penalized rewards (validation only; test & stress_bear untouched).
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from rltrade.env import EnvConfig
from rltrade.rnn.train import RnnConfig, train_rnn, train_rnn_oof
from rltrade.runner import RunSpec, run

DDQN_HP = dict(
    lr=7.876458856710097e-05,
    gamma=0.99,
    net_dims=(128, 128),
    batch_size=256,
    target_update=500,
    eps_fraction=0.25,
    replay_ratio=0.25,
)


def main():
    ap = argparse.ArgumentParser(description="E25 multi-regime 5m GRU + Long-or-Cash DDQN")
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gru-seed", type=int, default=0)
    ap.add_argument("--rl-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--rl-steps", type=int, default=500_000)
    ap.add_argument("--eval-every", type=int, default=100_000)
    ap.add_argument("--gru-max-steps", type=int, default=0)
    ap.add_argument("--gru-max-minutes", type=float, default=30.0)
    ap.add_argument("--oof", action="store_true", default=True)
    ap.add_argument("--no-oof", dest="oof", action="store_false")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Stage 1: 8-dim bottleneck GRU (with 4-fold expanding-window OOF)
    gru_dir = out_root / f"gru_5m_dim8_{'oof_' if args.oof else ''}s{args.gru_seed}"
    if (gru_dir / "metrics.json").exists():
        gru_m = json.loads((gru_dir / "metrics.json").read_text())
        print(f"[skip] GRU already trained (val MSE {gru_m['val']['mse']:.5f}, IC {gru_m['val']['ic_mean']:+.3f})")
    else:
        cfg = RnnConfig(
            arch="gru",
            hp=dict(mid_dim=192, num_layers=1, dropout=0.15, skip=False, bottleneck_dim=8),
            seq_len=128 if args.smoke else 512,        # 512 x 5m = 42.7 hours of context
            wup_dim=32 if args.smoke else 128,
            batch_size=32 if args.smoke else 128,
            optimizer="adamw",
            lr=1e-3,
            weight_decay=1e-3,
            label_noise=0.03,
            skip_head=288,
            max_steps=15 if args.smoke else args.gru_max_steps,
            max_minutes=0.0 if args.smoke else args.gru_max_minutes,
            valid_gap=5 if args.smoke else 50,
            valid_windows=16 if args.smoke else 256,
            seed=args.gru_seed,
            device=args.device,
            export_mode="bottleneck",
            no_cross_split_warmup=True,
        )
        if args.oof:
            gru_m = train_rnn_oof(cfg, args.prepared, gru_dir, n_folds=4, purge_bars=288)
        else:
            gru_m = train_rnn(cfg, args.prepared, gru_dir, save_factors=True)

    export_dim = int(gru_m.get("export_dim", 8))
    start_skip = int(gru_m.get("oof_valid_start", 288)) if args.oof else 288

    # 2. Baselines on 4h and 1h grids (exact 5m bar_minutes=5 annualization)
    configs = [
        ("4h_log", 48, "log_return", 100.0, {}),
        ("4h_dd", 48, "drawdown_penalized", 100.0, {"dd_coef": 0.5}),
        ("1h_log", 12, "log_return", 100.0, {}),
        ("1h_dd", 12, "drawdown_penalized", 100.0, {"dd_coef": 0.5}),
    ]
    if args.smoke:
        configs = configs[:1]

    summary_rows = []
    for gap_label, step_gap in (("4h", 48), ("1h", 12)):
        for bl in ("buy_and_hold", "cash"):
            bcfg = EnvConfig(state="A", factor_dim=export_dim, bar_minutes=5, step_gap=step_gap,
                             allow_short=False, max_position=2)
            brow = run(RunSpec("e25_baselines", bl, env=bcfg, tag=gap_label),
                       args.prepared, gru_dir, out_root / "rl", device=args.device, eval_splits=("val",))
            summary_rows.append({
                "config": f"baseline_{bl}_{gap_label}", "step_gap_5m": step_gap, "reward": "-",
                "seed": 0, "val_sharpe": brow["val_sharpe"], "val_return_pct": brow["val_cum_return_pct"],
                "val_mdd_pct": brow["val_max_drawdown_pct"], "val_trades": brow["val_num_trades"],
                "val_exposure_pct": brow["val_exposure_pct"],
            })

    # 3. Stage 2: Long-or-Cash graded-sizing DDQN (0% / 50% / 100%)
    rl_seeds = [0] if args.smoke else args.rl_seeds
    rl_hp = dict(DDQN_HP)
    if args.smoke:
        rl_hp.update(learning_starts=256, buffer_size=4096, batch_size=64, num_envs=4)

    for name, step_gap, reward, rscale, rkw in configs:
        for s in rl_seeds:
            env_cfg = EnvConfig(
                state="A",
                factor_dim=export_dim,
                bar_minutes=5,
                step_gap=step_gap,
                episode_bars=max(2016, step_gap * 90),     # >= 7 days (1h) or 15 days (4h) per episode
                start_skip=start_skip,
                allow_short=False,                         # Long-or-Cash only
                max_position=2,                            # Graded sizing: 0%, 50%, 100%
                holding_norm_bars=288,                     # 24h in 5m bars
                reward=reward,
                reward_scale=rscale,
                reward_kwargs=rkw,
            )
            spec = RunSpec(
                experiment=f"e25_{name}",
                agent="ddqn",
                seed=s,
                env=env_cfg,
                agent_hp=rl_hp,
                total_steps=1024 if args.smoke else args.rl_steps,
                eval_every=512 if args.smoke else args.eval_every,
                val_chunks=1,                              # exact single pass on val
                min_val_trades=5,
                tag="long_cash_g2",
            )
            row = run(spec, args.prepared, gru_dir, out_root / "rl", device=args.device, eval_splits=("val",))
            summary_rows.append({
                "config": name, "step_gap_5m": step_gap, "reward": reward, "seed": s,
                "val_sharpe": row["val_sharpe"], "val_return_pct": row["val_cum_return_pct"],
                "val_mdd_pct": row["val_max_drawdown_pct"], "val_trades": row["val_num_trades"],
                "val_exposure_pct": row["val_exposure_pct"],
            })

    df = pd.DataFrame(summary_rows)
    df.to_csv(out_root / "e25_summary.csv", index=False)
    print("\n=== E25 Multi-Regime 5m Validation Summary ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
