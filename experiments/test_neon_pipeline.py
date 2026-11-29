"""Verification tests for initiation/neon pipeline fixes and GRU bottleneck sweep."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch as th

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from rltrade.env import EnvConfig, Market, TradingEnv, run_policy
from rltrade.labels import labels_for_splits, seq_to_label
from rltrade.rnn import build_rnn
from rltrade.rnn.train import RnnConfig, train_rnn, train_rnn_oof
from rltrade.runner import CheckpointSelector, RunSpec, run


def test_gru_bottleneck_and_causality():
    th.manual_seed(0)
    x = th.randn(2, 32, 115)
    x_future_changed = x.clone()
    x_future_changed[:, 16:, :] += 5.0

    for k in (0, 8, 16, 32, 64):
        net = build_rnn("gru", 115, 8, mid_dim=64, num_layers=1, dropout=0.0, bottleneck_dim=k)
        net.eval()
        with th.no_grad():
            y1, _ = net(x)
            y2, _ = net(x_future_changed)
            z1, _ = net.encode(x)
            z2, _ = net.encode(x_future_changed)
        assert y1.shape == (2, 32, 8), (k, y1.shape)
        expected_z = 8 if k == 0 else k
        assert z1.shape == (2, 32, expected_z), (k, z1.shape)
        assert th.allclose(y1[:, :16], y2[:, :16], atol=1e-6), f"pred causality failed for k={k}"
        assert th.allclose(z1[:, :16], z2[:, :16], atol=1e-6), f"bottleneck causality failed for k={k}"
    print("[PASS] test_gru_bottleneck_and_causality (k in {0, 8, 16, 32, 64})")


def test_log_return_label_scale_invariance():
    rng = np.random.default_rng(42)
    rets = rng.normal(0.0, 0.001, size=2500)
    px1 = 40_000.0 * np.exp(np.cumsum(rets))
    px2 = 3.0 * px1

    y1_log, _ = seq_to_label(px1, mode="log")
    y2_log, _ = seq_to_label(px2, mode="log")
    assert np.allclose(y1_log, y2_log, atol=1e-6), "log labels should be scale-invariant"

    # Also verify labels_for_splits handles extra splits (e.g. stress_bear)
    splits = labels_for_splits({"train": px1, "val": px2, "test": px1, "stress_bear": px2}, mode="log")
    assert set(splits.keys()) == {"train", "val", "test", "stress_bear"}
    assert np.allclose(splits["train"], splits["val"], atol=1e-6)
    print("[PASS] test_log_return_label_scale_invariance")


def test_checkpoint_selector_margin_and_exact():
    sel = CheckpointSelector(metric="sharpe", min_trades=5, screen_margin=0.5)
    # Initial checkpoint: exact sharpe = 1.0
    el, ex = sel.consider({"sharpe": 0.9, "num_trades": 10}, lambda: {"sharpe": 1.0, "num_trades": 10},
                          lambda: {"w": 1}, steps=100)
    assert el is True and sel.score == 1.0
    # Next checkpoint: chunked sharpe = 0.7 (below 1.0, but within 0.5 margin), exact sharpe = 1.3
    el, ex = sel.consider({"sharpe": 0.7, "num_trades": 10}, lambda: {"sharpe": 1.3, "num_trades": 10},
                          lambda: {"w": 2}, steps=200)
    assert el is True and sel.score == 1.3 and sel.step == 200
    # already_exact=True should not call exact()
    called = []
    el, ex = sel.consider({"sharpe": 1.5, "num_trades": 10}, lambda: called.append(1) or {},
                          lambda: {"w": 3}, steps=300, already_exact=True)
    assert not called and sel.score == 1.5 and sel.step == 300
    print("[PASS] test_checkpoint_selector_margin_and_exact")


def test_end_to_end_synthetic_dims():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        prep = root / "prep"
        prep.mkdir()
        rng = np.random.default_rng(7)
        for s, n in (("train", 1600), ("val", 1200), ("test", 1200)):
            px = 50_000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.0005, size=n)))
            np.save(prep / f"alpha101_{s}.npy", rng.normal(0, 1, size=(n, 16)).astype(np.float32))
            np.save(prep / f"labels_{s}.npy", rng.uniform(-1, 1, size=(n - 900, 8)).astype(np.float32))
            np.savez(
                prep / f"market_{s}.npz",
                midpoint=px,
                spread=np.full(n, 10.0),
                time_ns=np.arange(n, dtype=np.int64) * 60_000_000_000,
                sentiment_score=np.full(n, 3.0, dtype=np.float32),
                risk_score=np.full(n, 2.0, dtype=np.float32),
            )

        for k in (8, 16, 32, 64):
            fdir = root / f"gru_{k}"
            cfg = RnnConfig(
                arch="gru",
                hp=dict(mid_dim=32, num_layers=1, dropout=0.0, bottleneck_dim=k),
                seq_len=64,
                wup_dim=16,
                batch_size=8,
                max_steps=4,
                valid_gap=2,
                valid_windows=4,
                device="cpu",
                amp=False,
                export_mode="bottleneck",
                no_cross_split_warmup=True,
            )
            m = train_rnn(cfg, prep, fdir, verbose=False, save_factors=True)
            assert m["export_dim"] == k
            assert np.load(fdir / "factors_train.npy").shape == (1600, k)
            assert np.load(fdir / "factors_val.npy").shape == (1200, k)

            spec = RunSpec(
                experiment=f"test_k{k}",
                agent="ddqn",
                seed=0,
                env=EnvConfig(state="A", factor_dim=0, step_gap=10, episode_bars=200,
                              start_skip=10, reward="log_return", reward_scale=100.0),
                agent_hp=dict(learning_starts=64, buffer_size=512, batch_size=32, num_envs=2, net_dims=(32, 32)),
                total_steps=128,
                eval_every=64,
                val_chunks=1,
                min_val_trades=1,
            )
            row = run(spec, prep, fdir, root / "rl", device="cpu", verbose=False, eval_splits=("val",))
            assert row["factor_dim"] == k and row["state_dim"] == 2 + k

        # Verify expanding-window OOF generation
        oof_dir = root / "gru_16_oof"
        oof_cfg = RnnConfig(
            arch="gru",
            hp=dict(mid_dim=32, num_layers=1, dropout=0.0, bottleneck_dim=16),
            seq_len=64,
            wup_dim=16,
            batch_size=8,
            max_steps=4,
            valid_gap=2,
            valid_windows=4,
            skip_head=16,
            device="cpu",
            amp=False,
            export_mode="bottleneck",
            no_cross_split_warmup=True,
        )
        oof_m = train_rnn_oof(oof_cfg, prep, oof_dir, n_folds=3, purge_bars=64, verbose=False)
        assert oof_m["oof"] is True and len(oof_m["oof_folds"]) == 2
        assert np.load(oof_dir / "factors_train.npy").shape == (1600, 16)
        assert np.load(oof_dir / "factors_val.npy").shape == (1200, 16)
    print("[PASS] test_end_to_end_synthetic_dims + OOF (k in {8, 16, 32, 64})")


if __name__ == "__main__":
    test_gru_bottleneck_and_causality()
    test_log_return_label_scale_invariance()
    test_checkpoint_selector_margin_and_exact()
    test_end_to_end_synthetic_dims()
    print("\nALL TESTS PASSED")
