"""Experiment runner: sweep GRU bottleneck output dimensions {8, 16, 32, 64} and train DDQN.

Uses E15's tuned GRU hyperparameters on `fixed_plus_long` (or any prepared dir), adds a
regularized `bottleneck_dim` layer (Linear -> LayerNorm -> Tanh) before the 8-horizon
supervised head, exports `factors_{split}.npy` of width k in {8, 16, 32, 64}, and trains
Double DQN on state A (validation only; test and stress_bear are never loaded by RL).

Example (full run on GPU):
    python run_gru_dim_sweep.py --prepared ../../data/prepared/fixed_plus_long \
        --out ../runs/gru_dim_sweep --dims 8 16 32 64 --step-gap 60 --reward log_return

Example (fast local smoke test):
    python run_gru_dim_sweep.py --prepared ../../data/prepared/fixed_plus_long \
        --out ../runs/gru_dim_smoke --dims 8 16 --smoke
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

# E15 selected GRU settings (from models_results/selected_factors_e15.json)
E15_GRU_BASE = dict(
    seq_len=2048,
    wup_dim=512,
    mid_dim=192,
    num_layers=1,
    dropout=0.10696636294609163,
    skip=False,
    lr=0.00124762020332832,
    weight_decay=0.00021157612970479863,
    optimizer="rmsprop",
    batch_size=128,
    label_noise=0.04906617258136636,
)

# E16 selected DDQN settings (from models_results/selected_agent_e16.json)
E16_DDQN_HP = dict(
    lr=7.876458856710097e-05,
    gamma=0.99,
    net_dims=(128, 128),
    batch_size=256,
    target_update=500,
    eps_fraction=0.21688871558794018,
    replay_ratio=0.25,
)


def main():
    ap = argparse.ArgumentParser(description="Sweep GRU bottleneck output dims (8, 16, 32, 64).")
    ap.add_argument("--prepared", required=True, help="Prepared dataset dir (e.g. initiation/data/prepared/fixed_plus_long)")
    ap.add_argument("--out", required=True, help="Output root for GRU factors and RL runs")
    ap.add_argument("--dims", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--export-mode", choices=["bottleneck", "both"], default="bottleneck",
                    help="'bottleneck' exports k dims; 'both' exports k + 8 dims")
    ap.add_argument("--gru-seed", type=int, default=0)
    ap.add_argument("--rl-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--step-gap", type=int, default=60, help="Decision interval in 1-min bars (default 60)")
    ap.add_argument("--reward", default="log_return", choices=["log_return", "net_asset_change", "diff_sharpe", "drawdown_penalized"])
    ap.add_argument("--reward-scale", type=float, default=100.0)
    ap.add_argument("--rl-steps", type=int, default=500_000)
    ap.add_argument("--eval-every", type=int, default=100_000)
    ap.add_argument("--gru-max-steps", type=int, default=0)
    ap.add_argument("--gru-max-minutes", type=float, default=45.0)
    ap.add_argument("--oof", action="store_true", help="Generate expanding-window OOF factors_train.npy")
    ap.add_argument("--oof-folds", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--smoke", action="store_true", help="Quick end-to-end smoke check")
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for dim in args.dims:
        gru_dir = out_root / f"gru_dim{dim}_{'oof_' if args.oof else ''}s{args.gru_seed}"
        if (gru_dir / "metrics.json").exists():
            gru_m = json.loads((gru_dir / "metrics.json").read_text())
            print(f"[skip] GRU dim={dim} already trained (val MSE {gru_m['val']['mse']:.5f})")
        else:
            seq_len = 256 if args.smoke else E15_GRU_BASE["seq_len"]
            wup_dim = 64 if args.smoke else E15_GRU_BASE["wup_dim"]
            cfg = RnnConfig(
                arch="gru",
                hp=dict(
                    mid_dim=E15_GRU_BASE["mid_dim"],
                    num_layers=E15_GRU_BASE["num_layers"],
                    dropout=E15_GRU_BASE["dropout"],
                    skip=E15_GRU_BASE["skip"],
                    bottleneck_dim=dim,
                ),
                seq_len=seq_len,
                wup_dim=wup_dim,
                batch_size=32 if args.smoke else E15_GRU_BASE["batch_size"],
                optimizer=E15_GRU_BASE["optimizer"],
                lr=E15_GRU_BASE["lr"],
                weight_decay=E15_GRU_BASE["weight_decay"],
                label_noise=E15_GRU_BASE["label_noise"],
                max_steps=20 if args.smoke else args.gru_max_steps,
                max_minutes=0.0 if args.smoke else args.gru_max_minutes,
                valid_gap=10 if args.smoke else 50,
                valid_windows=16 if args.smoke else 256,
                seed=args.gru_seed,
                device=args.device,
                export_mode=args.export_mode,
                no_cross_split_warmup=True,
            )
            if args.oof:
                gru_m = train_rnn_oof(cfg, args.prepared, gru_dir, n_folds=args.oof_folds)
            else:
                gru_m = train_rnn(cfg, args.prepared, gru_dir, save_factors=True)

        export_dim = int(gru_m.get("export_dim", dim))
        start_skip = int(gru_m.get("oof_valid_start", 1024)) if args.oof else 1024
        rl_seeds = [0] if args.smoke else args.rl_seeds
        rl_hp = dict(E16_DDQN_HP)
        if args.smoke:
            rl_hp.update(learning_starts=256, buffer_size=4096, batch_size=64, num_envs=4)

        for s in rl_seeds:
            env_cfg = EnvConfig(
                state="A",
                factor_dim=export_dim,
                step_gap=args.step_gap,
                episode_bars=max(4320, args.step_gap * 72),
                start_skip=start_skip,
                reward=args.reward,
                reward_scale=args.reward_scale,
            )
            spec = RunSpec(
                experiment=f"gru_dim{dim}",
                agent="ddqn",
                seed=s,
                env=env_cfg,
                agent_hp=rl_hp,
                total_steps=1024 if args.smoke else args.rl_steps,
                eval_every=512 if args.smoke else args.eval_every,
                val_chunks=1 if args.step_gap >= 30 else 16,
                min_val_trades=5,
                tag=f"{args.export_mode}_g{args.step_gap}",
            )
            row = run(spec, args.prepared, gru_dir, out_root / "rl", device=args.device, eval_splits=("val",))
            summary_rows.append({
                "bottleneck_dim": dim,
                "export_dim": export_dim,
                "gru_val_mse": gru_m["val"]["mse"],
                "gru_val_ic": gru_m["val"]["ic_mean"],
                "rl_seed": s,
                "val_sharpe": row["val_sharpe"],
                "val_return_pct": row["val_cum_return_pct"],
                "val_mdd_pct": row["val_max_drawdown_pct"],
                "val_trades": row["val_num_trades"],
            })

    df = pd.DataFrame(summary_rows)
    df.to_csv(out_root / "sweep_summary.csv", index=False)
    print("\n=== GRU Output Dimension Sweep Summary (Validation) ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
