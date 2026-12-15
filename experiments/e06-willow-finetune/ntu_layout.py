"""Map Willow detector events onto the layout the NTU decoder was trained on.

The NTU ``AlphaQubitV2`` checkpoints were trained on Stim's generated
``surface_code:rotated_memory_z`` circuits. Its ``FullMapper`` reads detector
coordinates from that circuit: stabilizers sit on a grid with spacing 2, the
four same-type neighbours of a stabilizer are the diagonals (+-2, +-2), and
the RoPE attention uses the raw (x, y) coordinates.

Willow circuits use Google's device coordinates, in which the surface code is
rotated by 45 degrees: same-type neighbours sit at (+-2, 0) and (0, +-2), and
the diagonals hold the opposite stabilizer type. The first E6 run fed those
coordinates (multiplied by 2) straight into ``FullMapper``. Every same-type
neighbour lookup then missed, so the model's spatial embedding saw no
neighbours at all and its attention geometry was rotated. That integration
defect is what this module replaces.

Instead of adapting the mapper, we permute Willow's detector columns into the
detector order of the matching Stim-generated circuit (same distance, same
number of rounds). The upstream ``FullMapper(d, rounds)`` is then used
unchanged, so the model sees inputs in exactly the format it was trained on.

The permutation is found by trying the 16 rigid maps (8 symmetries of the
square, with and without the 45 degree rotation), rescaling, and requiring the
Z-type and X-type stabilizer sets to coincide exactly. Several maps can fit
(the code has symmetries that preserve stabilizer types but move the logical
operator); ``choose_layout`` picks among them by decoding simulated Willow
shots with the reference circuit's matching graph, which fails at coin-flip
level if the logical observable does not line up.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np
import stim

_LINEAR_MAPS: list[np.ndarray] = []
for _rot45 in (False, True):
    _base = np.array([[1.0, -1.0], [1.0, 1.0]]) if _rot45 else np.eye(2)
    for _swap, _sx, _sy in itertools.product((False, True), (1, -1), (1, -1)):
        _d = np.array([[_sx, 0.0], [0.0, _sy]])
        _p = np.array([[0.0, 1.0], [1.0, 0.0]]) if _swap else np.eye(2)
        _LINEAR_MAPS.append(_d @ _p @ _base)


@dataclass
class LayoutMatch:
    """A detector permutation from a source circuit onto the Stim reference."""

    linear_map: list[list[float]]
    perm: np.ndarray  # perm[ref_index] = source_index
    ref_circuit: stim.Circuit = field(repr=False)

    def apply(self, det: np.ndarray) -> np.ndarray:
        return det[:, self.perm]


def reference_circuit(d: int, rounds: int, p: float = 0.0) -> stim.Circuit:
    """The circuit family the NTU checkpoints were trained on."""
    if p > 0:
        return stim.Circuit.generated(
            "surface_code:rotated_memory_z",
            distance=d,
            rounds=rounds,
            after_clifford_depolarization=p,
            after_reset_flip_probability=p,
            before_round_data_depolarization=p,
            before_measure_flip_probability=p,
        )
    return stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=rounds)


def _types(coords: dict[int, list[float]]) -> tuple[set, set]:
    """Z-type positions are those measured in the final (data-readout) layer."""
    t_max = max(v[2] for v in coords.values())
    z = {(v[0], v[1]) for v in coords.values() if math.isclose(v[2], t_max)}
    allpos = {(v[0], v[1]) for v in coords.values()}
    return z, allpos - z


def _normalise(points: np.ndarray, scale: float) -> np.ndarray:
    return np.round((points - points.min(axis=0)) * scale, 6)


def candidate_layouts(source: stim.Circuit, d: int, rounds: int) -> list[LayoutMatch]:
    """All rigid maps under which the source stabilizer layout equals the reference one."""
    ref = reference_circuit(d, rounds)
    rc = ref.get_detector_coordinates()
    sc = source.get_detector_coordinates()
    if len(rc) != len(sc):
        raise ValueError(f"detector count differs: source {len(sc)} vs reference {len(rc)}")
    if any(len(v) < 3 for v in sc.values()):
        raise ValueError("source detectors need (x, y, t) coordinates")

    r_times = sorted({round(v[2], 6) for v in rc.values()})
    s_times = sorted({round(v[2], 6) for v in sc.values()})
    if len(r_times) != len(s_times):
        raise ValueError(f"time layers differ: source {len(s_times)} vs reference {len(r_times)}")
    s_tidx = {t: i for i, t in enumerate(s_times)}
    r_tidx = {t: i for i, t in enumerate(r_times)}

    rz, rx = _types(rc)
    sz, sx = _types(sc)
    if (len(rz), len(rx)) != (len(sz), len(sx)):
        raise ValueError(f"stabilizer counts differ: source Z{len(sz)}/X{len(sx)} vs reference Z{len(rz)}/X{len(rx)}")

    r_all = np.array(sorted(rz | rx))
    r_ext = r_all.max(axis=0) - r_all.min(axis=0)
    r_min = r_all.min(axis=0)
    r_key = {}
    for i, v in rc.items():
        r_key[(round(v[0] - r_min[0], 6), round(v[1] - r_min[1], 6), r_tidx[round(v[2], 6)])] = i

    s_ids = np.array(sorted(sc))
    s_xy = np.array([sc[i][:2] for i in s_ids], dtype=float)
    s_t = np.array([s_tidx[round(sc[i][2], 6)] for i in s_ids])

    matches = []
    for A in _LINEAR_MAPS:
        q = s_xy @ A.T
        ext = q.max(axis=0) - q.min(axis=0)
        if np.any(ext == 0) or not np.allclose(ext[0] / r_ext[0], ext[1] / r_ext[1]):
            continue
        qn = _normalise(q, r_ext[0] / ext[0])
        perm = np.full(len(rc), -1, dtype=np.int64)
        ok = True
        for k, sid in enumerate(s_ids):
            ref_i = r_key.get((qn[k, 0], qn[k, 1], int(s_t[k])))
            if ref_i is None or perm[ref_i] != -1:
                ok = False
                break
            perm[ref_i] = sid
        if ok and np.all(perm >= 0):
            matches.append(LayoutMatch(A.tolist(), perm, ref))
    return matches


def matching_error_through_layout(
    match: LayoutMatch, det: np.ndarray, obs: np.ndarray, *, d: int, rounds: int, p: float = 0.003
) -> float:
    """Decode remapped shots with the reference circuit's matching graph.

    If the layout and the logical observable line up, this is close to what
    matching gets with the source's own model. If the observable is a
    different representative or the time order is wrong, it is near 50%.
    """
    import pymatching

    dem = reference_circuit(d, rounds, p).detector_error_model(decompose_errors=True)
    m = pymatching.Matching.from_detector_error_model(dem)
    pred = m.decode_batch(match.apply(det).astype(np.uint8)).astype(bool)
    return float(np.any(pred != obs.astype(bool), axis=1).mean())


def choose_layout(
    source: stim.Circuit, d: int, rounds: int, *, shots: int = 20_000, seed: int = 0
) -> tuple[LayoutMatch, list[dict]]:
    """Pick the candidate whose observable agrees with the reference, using simulated source shots."""
    cands = candidate_layouts(source, d, rounds)
    if not cands:
        raise ValueError("no rigid map takes the source stabilizer layout onto the reference layout")
    det, obs = source.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    report = []
    for c in cands:
        err = matching_error_through_layout(c, det, obs, d=d, rounds=rounds)
        report.append({"linear_map": c.linear_map, "matching_error_via_reference": err})
    best = int(np.argmin([r["matching_error_via_reference"] for r in report]))
    return cands[best], report


def same_type_neighbour_fill(mapper) -> dict[str, float]:
    """Fraction of same-type neighbour slots that hold a real stabilizer (diagnostic).

    For the Stim reference at d = 7 this is about 0.77 (boundary stabilizers
    have fewer neighbours). For the old Willow mapper path it was 0.
    """
    mi = mapper.mapping_info
    z = (mi.z_neighbors < mi.num_z).float().mean().item()
    x = (mi.x_neighbors < mi.num_x).float().mean().item()
    return {"z": round(z, 4), "x": round(x, 4)}
