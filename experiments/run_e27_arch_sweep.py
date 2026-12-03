"""E27: Multi-regime 5m GRU output width sweep (8, 16, 32, 64) x RL architecture (DDQN vs D3QN).

Builds directly on E25's winning `1h_dd` setup (2020-2025 5m multi-regime train, 12 targets:
8 log-return + 4 forward realized-volatility horizons, 4-fold expanding-window OOF GRU,
1-hour Long-or-Cash graded 0%/50%/100% sizing, drawdown_penalized reward with lam=0.5).

Why test {8, 16, 32, 64} again here?
  With 12 supervised targets (8 return + 4 volatility), dim=8 is narrower than the target space
  itself. Testing 16, 32, and 64 checks whether preserving full return+volatility + regime
  context improves downstream RL, comparing:
    - ddqn (128, 128) : pure controlled comparison against E25's dim=8 baseline (reused if present)
    - d3qn (256, 256) : higher-capacity Dueling Double DQN (separates regime value V(s) from
                        action advantage A(s, a)) so wider GRU states aren't bottlenecked.

Validation ONLY (`val`); `test` and `stress_bear` are never loaded or scored here.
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

D3QN_HP = dict(
    lr=7.876458856710097e-05,
    gamma=0.99,
    net_dims=(256, 256),
    batch_size=256,
    target_update=500,
    eps_fraction=0.25,
    replay_ratio=0.25,
)


def main():
    ap = argparse.ArgumentParser(description="E27 multi-regime 5m GRU width (8/16/32/64) + DDQN/D3QN sweep")
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--e25-dir", default="", help="Optional existing e25_runs dir to reuse dim=8 OOF GRU & DDQN seeds")
    ap.add_argument("--dims", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--agents", nargs="+", default=["ddqn", "d3qn"], choices=["ddqn", "d3qn"])
    ap.add_argument("--gru-seed", type=int, default=0)
    ap.add_argument("--rl-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--rl-steps", type=int, default=500_000)
    ap.add_argument("--eval-every", type=int, default=100_000)
    ap.add_argument("--gru-max-steps", type=int, default=0)
    ap.add_argument("--gru-max-minutes", type=float, default=20.0)
    ap.add_argument("--oof", action="store_true", default=True)
    ap.add_argument("--no-oof", dest="oof", action="store_false")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    e25_root = Path(args.e25_dir) if args.e25_dir else None

    rl_seeds = [0] if args.smoke else args.rl_seeds
    summary_rows = []

    for dim in args.dims:
        # 1. Stage 1: OOF GRU with bottleneck_dim = dim (reuse E25's dim=8 if available)
        reused_gru = e25_root / f"gru_5m_dim{dim}_{'oof_' if args.oof else ''}s{args.gru_seed}" if e25_root else None
        if reused_gru is not None and (reused_gru / "metrics.json").exists():
            gru_dir = reused_gru
            gru_m = json.loads((gru_dir / "metrics.json").read_text())
            print(f"[reuse E25] GRU dim={dim} -> {gru_dir} (val MSE {gru_m['val']['mse']:.5f}, IC {gru_m['val']['ic_mean']:+.4f})")
        else:
            gru_dir = out_root / f"gru_5m_dim{dim}_{'oof_' if args.oof else ''}s{args.gru_seed}"
            if (gru_dir / "metrics.json").exists():
                gru_m = json.loads((gru_dir / "metrics.json").read_text())
                print(f"[skip] GRU dim={dim} already trained (val MSE {gru_m['val']['mse']:.5f}, IC {gru_m['val']['ic_mean']:+.4f})")
            else:
                cfg = RnnConfig(
                    arch="gru",
                    hp=dict(mid_dim=192, num_layers=1, dropout=0.15, skip=False, bottleneck_dim=dim),
                    seq_len=128 if args.smoke else 512,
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

        export_dim = int(gru_m.get("export_dim", dim))
        start_skip = int(gru_m.get("oof_valid_start", 288)) if args.oof else 288

        # 2. Stage 2: RL agents (1h Long-or-Cash graded 0/50/100%, drawdown_penalized lam=0.5)
        for ag_name in args.agents:
            hp = dict(DDQN_HP if ag_name == "ddqn" else D3QN_HP)
            if args.smoke:
                hp.update(learning_starts=256, buffer_size=4096, batch_size=64, num_envs=4)

            for s in rl_seeds:
                # Reuse E25's already-trained dim=8 ddqn seeds when available
                e25_m = (e25_root / "rl" / "models" / "e25_1h_dd" / f"ddqn_A_drawdown_penalized_long_cash_g2_s{s}" / "metrics.json") \
                    if (e25_root and dim == 8 and ag_name == "ddqn" and not args.smoke) else None
                if e25_m is not None and e25_m.exists():
                    row = json.loads(e25_m.read_text())["row"]
                    print(f"[reuse E25] dim=8 ddqn s{s} | val sharpe {row['val_sharpe']:+.3f} ret {row['val_cum_return_pct']:+.2f}%")
                else:
                    env_cfg = EnvConfig(
                        state="A",
                        factor_dim=export_dim,
                        bar_minutes=5,
                        step_gap=12,                        # 1-hour decisions
                        episode_bars=2016,                  # 7-day training episodes
                        start_skip=start_skip,
                        allow_short=False,                  # Long-or-Cash only
                        max_position=2,                     # Graded sizing: 0%, 50%, 100%
                        holding_norm_bars=288,
                        reward="drawdown_penalized",
                        reward_scale=100.0,
                        reward_kwargs={"lam": 0.5},
                    )
                    spec = RunSpec(
                        experiment=f"e27_dim{dim}_{ag_name}",
                        agent=ag_name,
                        seed=s,
                        env=env_cfg,
                        agent_hp=hp,
                        total_steps=1024 if args.smoke else args.rl_steps,
                        eval_every=512 if args.smoke else args.eval_every,
                        val_chunks=1,
                        min_val_trades=5,
                        tag="long_cash_g2",
                    )
                    row = run(spec, args.prepared, gru_dir, out_root / "rl", device=args.device, eval_splits=("val",))

                summary_rows.append({
                    "dim": dim,
                    "agent": ag_name,
                    "net_dims": "x".join(map(str, hp["net_dims"])),
                    "gru_val_mse": gru_m["val"]["mse"],
                    "gru_val_ic": gru_m["val"]["ic_mean"],
                    "seed": s,
                    "val_sharpe": row["val_sharpe"],
                    "val_return_pct": row["val_cum_return_pct"],
                    "val_mdd_pct": row["val_max_drawdown_pct"],
                    "val_trades": row["val_num_trades"],
                    "val_exposure_pct": row["val_exposure_pct"],
                })

    # Reference 1h buy-and-hold baseline
    bh_cfg = EnvConfig(state="A", factor_dim=int(summary_rows[0]["dim"]), bar_minutes=5, step_gap=12,
                       allow_short=False, max_position=2)
    first_gru = (e25_root / f"gru_5m_dim{args.dims[0]}_{'oof_' if args.oof else ''}s{args.gru_seed}") \
        if (e25_root and (e25_root / f"gru_5m_dim{args.dims[0]}_{'oof_' if args.oof else ''}s{args.gru_seed}" / "metrics.json").exists()) \
        else (out_root / f"gru_5m_dim{args.dims[0]}_{'oof_' if args.oof else ''}s{args.gru_seed}")
    bh_row = run(RunSpec("e27_baselines", "buy_and_hold", env=bh_cfg, tag="1h"),
                 args.prepared, first_gru, out_root / "rl", device=args.device, eval_splits=("val",))

    df = pd.DataFrame(summary_rows)
    df.to_csv(out_root / "e27_arch_summary.csv", index=False)

    print("\n=== E27 Per-Seed Validation Results ===")
    print(df.round(4).to_string(index=False))
    print(f"\nReference 1h Buy & Hold (val): Sharpe {bh_row['val_sharpe']:+.4f} | Return {bh_row['val_cum_return_pct']:+.2f}% | MDD {bh_row['val_max_drawdown_pct']:.2f}%")
    print("\n=== E27 Aggregated Summary (Mean +/- Std over Seeds, Validation Only) ===")
    agg = df.groupby(["dim", "agent"])[["gru_val_mse", "gru_val_ic", "val_sharpe", "val_return_pct", "val_mdd_pct", "val_trades", "val_exposure_pct"]].agg(["mean", "std"]).round(4)
    print(agg)


if __name__ == "__main__":
    main()
