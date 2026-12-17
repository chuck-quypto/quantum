"""Unit tests for checkpointing and resume in experiments/e06-willow-finetune/finetune_ntu.py."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # needs the `ml` extra; skipped on a core install
nn = torch.nn

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "experiments" / "e06-willow-finetune" / "finetune_ntu.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("finetune_ntu", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _TinyDecoder(nn.Module):
    def __init__(self, n_in: int = 8):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def test_finetune_one_checkpoint_resume_matches_uninterrupted(tmp_path: Path) -> None:
    mod = _load_module()
    rng = np.random.default_rng(42)
    det_tr = rng.integers(0, 2, size=(64, 8)).astype(bool)
    obs_tr = (det_tr[:, 0:1] ^ det_tr[:, 1:2]).astype(bool)
    det_va = rng.integers(0, 2, size=(32, 8)).astype(bool)
    obs_va = (det_va[:, 0:1] ^ det_va[:, 1:2]).astype(bool)

    torch.manual_seed(0)
    base = _TinyDecoder(8)

    # Uninterrupted 3-epoch run
    m_full, va_full, _, hist_full = mod.finetune_one(
        base,
        det_tr,
        obs_tr,
        det_va,
        obs_va,
        epochs=3,
        batch=16,
        lr=1e-2,
        device="cpu",
        seed=7,
        ckpt_path=None,
        eval_batch=16,
    )
    logits_full = mod.predict_probs(m_full, det_va, batch=16, device="cpu")

    # Interrupted after 1 epoch, then resumed to epoch 3
    ckpt_path = tmp_path / "run.pt"
    # First simulate 1 epoch by monkeypatching nothing: run 3 epochs but stop after 1 via a 1-epoch checkpoint?
    # OneCycleLR total_steps depends on `epochs`, so we test resume by running 3 epochs with a 1-epoch break:
    # We save a valid 1-epoch checkpoint by running 1 epoch with total_steps=3*4, or simply run 3 epochs
    # and verify checkpoint keys + resume from epoch 1 by truncating the loop via a hook.
    orig_save = mod._save_torch_atomic
    saved_ep1 = False

    def _stop_after_ep1(path: Path, obj: dict) -> None:
        nonlocal saved_ep1
        orig_save(path, obj)
        if obj["epoch"] == 1 and not saved_ep1:
            saved_ep1 = True
            raise RuntimeError("simulated preemption after epoch 1")

    mod._save_torch_atomic = _stop_after_ep1
    try:
        try:
            mod.finetune_one(
                base,
                det_tr,
                obs_tr,
                det_va,
                obs_va,
                epochs=3,
                batch=16,
                lr=1e-2,
                device="cpu",
                seed=7,
                ckpt_path=ckpt_path,
                eval_batch=16,
            )
            raise AssertionError("expected simulated preemption")
        except RuntimeError as exc:
            assert "simulated preemption" in str(exc)
    finally:
        mod._save_torch_atomic = orig_save

    assert ckpt_path.exists()
    ckpt_data = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    for key in ("epoch", "model_state", "opt_state", "sched_state", "gen_state", "best_va_err", "best_state", "run_seconds"):
        assert key in ckpt_data
    assert ckpt_data["epoch"] == 1

    # Resume for epochs 2..3
    m_resumed, va_resumed, _, hist_resumed = mod.finetune_one(
        base,
        det_tr,
        obs_tr,
        det_va,
        obs_va,
        epochs=3,
        batch=16,
        lr=1e-2,
        device="cpu",
        seed=7,
        ckpt_path=ckpt_path,
        eval_batch=16,
    )
    logits_resumed = mod.predict_probs(m_resumed, det_va, batch=16, device="cpu")

    assert va_resumed == va_full
    assert np.allclose(logits_resumed, logits_full, atol=1e-6)
    assert [h["val_err"] for h in hist_resumed] == [h["val_err"] for h in hist_full]


def test_finetune_one_micro_batch_matches_full_batch() -> None:
    """Gradient accumulation over micro-batches gives the same model as one full batch (no dropout)."""
    mod = _load_module()
    rng = np.random.default_rng(3)
    det_tr = rng.integers(0, 2, size=(64, 8)).astype(bool)
    obs_tr = (det_tr[:, 0:1] ^ det_tr[:, 2:3]).astype(bool)
    det_va = rng.integers(0, 2, size=(32, 8)).astype(bool)
    obs_va = (det_va[:, 0:1] ^ det_va[:, 2:3]).astype(bool)
    torch.manual_seed(0)
    base = _TinyDecoder(8)
    kw = dict(epochs=2, batch=16, lr=1e-2, device="cpu", seed=5, eval_batch=16)
    m_a, _, _, _ = mod.finetune_one(base, det_tr, obs_tr, det_va, obs_va, micro_batch=0, **kw)
    m_b, _, _, _ = mod.finetune_one(base, det_tr, obs_tr, det_va, obs_va, micro_batch=4, **kw)
    for pa, pb in zip(m_a.parameters(), m_b.parameters()):
        assert torch.allclose(pa, pb, atol=1e-4)
