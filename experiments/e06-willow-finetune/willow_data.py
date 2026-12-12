"""Loader and deterministic train/val/test splitter for Google Willow QEC datasets (Zenodo 13273331)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import stim


@dataclass
class WillowSplit:
    name: str
    circuit: stim.Circuit
    dem: stim.DetectorErrorModel
    det_train: np.ndarray
    obs_train: np.ndarray
    det_val: np.ndarray
    obs_val: np.ndarray
    det_test: np.ndarray
    obs_test: np.ndarray


def _find_first(folder: Path, patterns: tuple[str, ...]) -> Path:
    for pat in patterns:
        matches = sorted(folder.glob(pat))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"None of {patterns} found in {folder}")


def load_willow_folder(
    folder: Path,
    *,
    train_frac: float = 0.70,
    val_frac: float = 0.10,
    split_seed: int = 2026,
) -> WillowSplit:
    """Load one Willow surface-code experiment folder with a fixed train/val/test split."""
    folder = Path(folder)
    stim_path = _find_first(folder, ("circuit_noisy_si1000.stim", "circuit_noisy.stim", "*noisy*.stim", "*.stim"))
    dem_path = _find_first(
        folder,
        (
            "decoding_results/correlated_matching_decoder_with_rl_optimized_prior/error_model.dem",
            "decoding_results/correlated_matching_decoder_with_si1000_prior/error_model.dem",
            "pij_from_circuit.dem",
            "circuit_detector_error_model.dem",
            "*pij*.dem",
            "*.dem",
        ),
    )
    det_path = _find_first(folder, ("detection_events.b8", "*detection_events*.b8"))
    obs_path = _find_first(folder, ("obs_flips_actual.b8", "obs_flips_actual.01", "*obs_flips_actual*.01", "*obs_flips*.b8"))

    circuit = stim.Circuit.from_file(stim_path)
    dem = stim.DetectorErrorModel.from_file(dem_path)

    det = stim.read_shot_data_file(
        path=det_path,
        format="b8",
        num_detectors=circuit.num_detectors,
        bit_packed=False,
    ).astype(bool)

    obs_fmt = "01" if obs_path.suffix == ".01" else "b8"
    obs = stim.read_shot_data_file(
        path=obs_path,
        format=obs_fmt,
        num_observables=circuit.num_observables,
        bit_packed=False,
    ).astype(bool)

    n = len(det)
    if len(obs) != n:
        raise ValueError(f"Shot count mismatch in {folder}: det={n}, obs={len(obs)}")

    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(n)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    tr_idx = perm[:n_train]
    va_idx = perm[n_train : n_train + n_val]
    te_idx = perm[n_train + n_val :]

    return WillowSplit(
        name=folder.name,
        circuit=circuit,
        dem=dem,
        det_train=det[tr_idx],
        obs_train=obs[tr_idx],
        det_val=det[va_idx],
        obs_val=obs[va_idx],
        det_test=det[te_idx],
        obs_test=obs[te_idx],
    )
