"""Tests for the Willow -> NTU reference layout permutation (no checkpoint or Willow data needed)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import stim

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ntu_layout


def _rotated_copy(circuit: stim.Circuit, A: np.ndarray, offset=(3.0, 5.0)) -> stim.Circuit:
    """Same circuit, with detector (x, y) moved by a rigid map, mimicking device coordinates."""
    out = stim.Circuit()
    for inst in circuit.flattened():
        if inst.name == "DETECTOR":
            x, y, t = inst.gate_args_copy()
            nx, ny = A @ np.array([x, y]) + np.array(offset)
            out.append("DETECTOR", inst.targets_copy(), [float(nx), float(ny), t])
        else:
            out.append(inst)
    return out


def test_identity_layout_is_found():
    ref = ntu_layout.reference_circuit(5, 4, 0.003)
    match, report = ntu_layout.choose_layout(ref, 5, 4, shots=4000)
    assert np.array_equal(match.perm, np.arange(ref.num_detectors))
    assert min(r["matching_error_via_reference"] for r in report) < 0.05


def test_rotated_45_layout_recovers_reference_order():
    ref = ntu_layout.reference_circuit(5, 4, 0.003)
    A = 0.5 * np.array([[1.0, 1.0], [-1.0, 1.0]])  # 45 degree turn, like Google device coordinates
    src = _rotated_copy(ref, A)
    match, report = ntu_layout.choose_layout(src, 5, 4, shots=4000)
    assert np.array_equal(match.perm, np.arange(ref.num_detectors))
    errs = sorted(r["matching_error_via_reference"] for r in report)
    assert errs[0] < 0.05


def test_wrong_layout_decodes_near_chance():
    """The selection signal works: a deliberately scrambled permutation decodes badly."""
    ref = ntu_layout.reference_circuit(5, 4, 0.003)
    det, obs = ref.compile_detector_sampler(seed=1).sample(4000, separate_observables=True)
    rng = np.random.default_rng(0)
    bad = ntu_layout.LayoutMatch([[1, 0], [0, 1]], rng.permutation(ref.num_detectors), ref)
    good = ntu_layout.LayoutMatch([[1, 0], [0, 1]], np.arange(ref.num_detectors), ref)
    assert ntu_layout.matching_error_through_layout(good, det, obs, d=5, rounds=4) < 0.05
    assert ntu_layout.matching_error_through_layout(bad, det, obs, d=5, rounds=4) > 0.2


def _ntu_dir() -> Path | None:
    import os

    for p in (os.environ.get("NTU_DIR"), Path(__file__).resolve().parents[2] / ".data/ntu-decoder/codes/Surface",
              Path("/tmp/ntu-decoder/codes/Surface")):
        if p and (Path(p) / "transformer.py").exists():
            return Path(p)
    return None


def test_layout_swap_matches_fresh_model(tmp_path):
    """Swapping round-count buffers on one model gives the same outputs as building it for that count."""
    import pytest
    torch = pytest.importorskip("torch")  # needs the `ml` extra

    nd = _ntu_dir()
    if nd is None:
        pytest.skip("upstream NTU code not present")
    import ntu_model

    A, FM = ntu_model.load_ntu_classes(nd)
    torch.manual_seed(0)
    src = A(FM(3, 3), d_model=64, n_heads=4)
    ck = tmp_path / "m.pth"
    torch.save({"model_state": src.state_dict()}, ck)
    m3, rep = ntu_model.load_ntu_model(A, FM(3, 3), ck, "cpu", d_model=64, n_heads=4)
    assert rep["missing_nonbuffer"] == 0 and rep["unexpected_nonbuffer"] == 0
    m5, _ = ntu_model.load_ntu_model(A, FM(3, 5), ck, "cpu", d_model=64, n_heads=4)
    det, _ = ntu_layout.reference_circuit(3, 5, 0.01).compile_detector_sampler(seed=0).sample(16, separate_observables=True)
    want = ntu_model.predict_logits(m5, det, batch=16, device="cpu")
    ntu_model.use_layout(m3, ntu_model.layout_tensors(m3, FM(3, 5)))
    got = ntu_model.predict_logits(m3, det, batch=16, device="cpu")
    assert np.allclose(got, want, atol=1e-5)


def test_partial_checkpoint_is_rejected(tmp_path):
    import pytest
    torch = pytest.importorskip("torch")  # needs the `ml` extra

    nd = _ntu_dir()
    if nd is None:
        pytest.skip("upstream NTU code not present")
    import ntu_model

    A, FM = ntu_model.load_ntu_classes(nd)
    state = A(FM(3, 3), d_model=64, n_heads=4).state_dict()
    state.pop("head.weight")
    ck = tmp_path / "bad.pth"
    torch.save(state, ck)
    with pytest.raises(RuntimeError):
        ntu_model.load_ntu_model(A, FM(3, 3), ck, "cpu", d_model=64, n_heads=4)


def test_real_willow_d7_layout_is_unique_and_consistent():
    fx = Path(__file__).resolve().parent / "fixtures" / "d7_at_q6_7" / "circuit_noisy_si1000.stim"
    if not fx.exists():
        import pytest

        pytest.skip("Willow fixture missing")
    circ = stim.Circuit.from_file(fx)
    match, report = ntu_layout.choose_layout(circ, 7, 10, shots=10_000)
    errs = sorted(r["matching_error_via_reference"] for r in report)
    assert errs[0] < 0.01 and all(e > 0.1 for e in errs[1:])
    assert sorted(match.perm.tolist()) == list(range(circ.num_detectors))
