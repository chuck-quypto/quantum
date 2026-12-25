"""Checkers for StimBench. Each returns (passed, detail)."""
from __future__ import annotations

import math

import numpy as np
import stim


def _rate_ok(got: float, exp: float, shots: int, rel: float) -> bool:
    if not isinstance(got, (int, float, np.floating)) or not math.isfinite(got):
        return False
    tol = max(rel * exp, 5 * math.sqrt(max(exp * (1 - exp), 1e-12) / shots))
    return abs(float(got) - exp) <= tol


def _strip(circuit: stim.Circuit, drop: tuple[str, ...]) -> list[str]:
    return [ln.strip() for ln in str(circuit.flattened()).splitlines() if ln.strip() and not ln.strip().startswith(drop)]


def _stats(c: stim.Circuit, shots: int) -> tuple[float, float]:
    det, obs = c.compile_detector_sampler(seed=11).sample(shots, separate_observables=True)
    return float(det.any(axis=1).mean()), float(obs.any(axis=1).mean())


def circuit_matches(got, expected, params):
    if not isinstance(got, stim.Circuit):
        return False, "solve() did not return a stim.Circuit"
    ref = eval(params["expr"], {"stim": stim})  # expression comes from tasks.py, not from the candidate
    if (got.num_qubits, got.num_detectors, got.num_observables) != (ref.num_qubits, ref.num_detectors, ref.num_observables):
        return False, "qubit, detector or observable count differs from the specification"
    try:
        dem = got.detector_error_model(decompose_errors=True)
    except ValueError as e:
        return False, f"detector error model failed: {str(e)[:120]}"
    if len(got.shortest_graphlike_error()) != params["distance"]:
        return False, "circuit distance is wrong"
    if not dem.approx_equals(ref.detector_error_model(decompose_errors=True), atol=1e-9):
        return False, "noise does not match the specification (detector error models differ)"
    return True, "detector error model matches"


def handbuilt(got, expected, params):
    if not isinstance(got, stim.Circuit):
        return False, "solve() did not return a stim.Circuit"
    names = {inst.name for inst in got.flattened()}
    for need in params.get("require", []):
        if need not in names:
            return False, f"missing required instruction {need}"
    for bad in params.get("forbid", []):
        if bad in names:
            return False, f"contains noise that was not asked for: {bad}"
    if got.num_qubits > params["max_qubits"]:
        return False, "uses more qubits than specified"
    if (got.num_detectors, got.num_observables) != (params["detectors"], params["observables"]):
        return False, f"expected {params['detectors']} detectors and {params['observables']} observables"
    try:
        got.detector_error_model(decompose_errors=False)
    except ValueError as e:
        return False, f"detectors or observables are not deterministic: {str(e)[:120]}"
    if "distance" in params and len(got.shortest_graphlike_error()) != params["distance"]:
        return False, "shortest undetectable logical error has the wrong length"
    if "undetectable_weight" in params:
        w = len(got.search_for_undetectable_logical_errors(dont_explore_detection_event_sets_with_size_above=6,
                                                           dont_explore_edges_with_degree_above=6,
                                                           dont_explore_edges_increasing_symptom_degree=False))
        if w != params["undetectable_weight"]:
            return False, f"shortest undetectable logical error has weight {w}"
    if "ler_shots" in params:
        n = params["ler_shots"]
        any_det, raw_obs = _stats(got, n)
        if not (_rate_ok(any_det, expected["any_detection"], n, 0.03) and _rate_ok(raw_obs, expected["raw_observable"], n, 0.05)):
            return False, "detection or observable statistics do not match the specified noise"
    return True, "structure and statistics match"


def exact(got, expected, params):
    kind = params["kind"]
    try:
        if kind == "float":
            ok = math.isclose(float(got), float(expected), rel_tol=1e-6, abs_tol=1e-9)
        elif kind == "int":
            ok = int(got) == int(expected) and not isinstance(got, bool)
        else:
            ok = [int(x) for x in got] == [int(x) for x in expected]
    except (TypeError, ValueError):
        ok = False
    return ok, "exact match" if ok else "wrong value"


def rate(got, expected, params):
    ok = _rate_ok(got, expected, params["shots"], params.get("rel", 0.10))
    return ok, "within tolerance" if ok else "outside tolerance"


def rate_pair(got, expected, params):
    try:
        a, b = got
    except (TypeError, ValueError):
        return False, "expected a pair"
    ok = _rate_ok(a, expected[0], params["shots"], 0.10) and _rate_ok(b, expected[1], params["shots"], 0.10)
    return ok, "within tolerance" if ok else "outside tolerance"


def ratio(got, expected, params):
    try:
        ok = abs(float(got) - expected) <= params["rel"] * expected
    except (TypeError, ValueError):
        ok = False
    return ok, "within tolerance" if ok else "outside tolerance"


def band(got, expected, params):
    try:
        ok = abs(float(got) - expected) <= params["abs"]
    except (TypeError, ValueError):
        ok = False
    return ok, "within band" if ok else "outside band"


def sinter_table(got, expected, params):
    if not isinstance(got, dict):
        return False, "expected a dict"
    for key, exp_rate in expected.items():
        d, p = key.split("|")
        entry = got.get((int(d), float(p)))
        if entry is None:
            return False, f"missing point ({d}, {p})"
        shots, errors = entry
        if shots < params["min_shots"] or not _rate_ok(errors / shots, exp_rate, params["min_shots"], 0.12):
            return False, f"point ({d}, {p}) has too few shots or the wrong rate"
    return True, "all points within tolerance"


def fixed(got, expected, params):
    if not isinstance(got, stim.Circuit):
        return False, "solve() did not return a stim.Circuit"
    orig = stim.Circuit(params["original"])
    if _strip(got, ("DETECTOR",)) != _strip(orig, ("DETECTOR",)):
        return False, "instructions other than detectors were changed"
    if got.num_detectors != params["detectors"]:
        return False, f"expected {params['detectors']} detectors"
    if params.get("independent"):
        seen, rows = 0, []  # measurements so far; rec[-k] in a DETECTOR is measurement seen - k
        for inst in got.flattened():
            if inst.name == "DETECTOR":
                v = 0
                for t in inst.targets_copy():
                    v ^= 1 << (seen + t.value)
                rows.append(v)
            elif inst.name not in ("OBSERVABLE_INCLUDE", "TICK", "QUBIT_COORDS", "SHIFT_COORDS"):
                one = stim.Circuit()
                one.append(inst)
                seen += one.num_measurements
        basis: dict[int, int] = {}  # GF(2) elimination by highest set bit
        for v in rows:
            while v:
                h = v.bit_length() - 1
                if h not in basis:
                    basis[h] = v
                    break
                v ^= basis[h]
            else:
                return False, "some detectors are products of others"
        seen, v = 0, 0  # the observable must not be a product of detectors
        for inst in got.flattened():
            if inst.name == "OBSERVABLE_INCLUDE":
                for t in inst.targets_copy():
                    v ^= 1 << (seen + t.value)
            elif inst.name not in ("DETECTOR", "TICK", "QUBIT_COORDS", "SHIFT_COORDS"):
                one = stim.Circuit()
                one.append(inst)
                seen += one.num_measurements
        while v:
            h = v.bit_length() - 1
            if h not in basis:
                break
            v ^= basis[h]
        else:
            return False, "the observable is a product of detectors"
    try:
        got.detector_error_model(decompose_errors=False)
    except ValueError as e:
        return False, f"still not deterministic: {str(e)[:120]}"
    if "distance" in params:
        try:
            if len(got.shortest_graphlike_error()) != params["distance"]:
                return False, "distance is wrong"
        except ValueError:
            return False, "no logical error found; the observable is not protected as specified"
    if "undetectable_weight" in params:
        w = len(got.search_for_undetectable_logical_errors(dont_explore_detection_event_sets_with_size_above=6,
                                                           dont_explore_edges_with_degree_above=6,
                                                           dont_explore_edges_increasing_symptom_degree=False))
        if w != params["undetectable_weight"]:
            return False, f"shortest undetectable logical error has weight {w}"
    return True, "fixed"


def dem_matches(got, expected, params):
    """The candidate circuit's detector error model must equal the reference's (stored as text)."""
    if not isinstance(got, stim.Circuit):
        return False, "solve() did not return a stim.Circuit"
    ref = stim.DetectorErrorModel(expected["dem"])
    if (got.num_detectors, got.num_observables) != (expected["detectors"], expected["observables"]):
        return False, "detector or observable count differs from the base circuit"
    try:
        dem = got.detector_error_model(decompose_errors=False, flatten_loops=True, approximate_disjoint_errors=True)
    except ValueError as e:
        return False, f"detector error model failed: {str(e)[:120]}"
    if not dem.approx_equals(ref, atol=1e-9):
        return False, "noise does not match the specification (detector error models differ)"
    return True, "detector error model matches"


def reordered(got, expected, params):
    """Only whole CX layers (each with its DEPOLARIZE2 line) may move, between the CX slots of one round."""
    if not isinstance(got, stim.Circuit):
        return False, "solve() did not return a stim.Circuit"
    orig = str(stim.Circuit(params["original"]).flattened()).splitlines()
    new = str(got.flattened()).splitlines()
    if len(orig) != len(new):
        return False, "instruction count changed"
    cx = [k for k, ln in enumerate(orig) if ln.startswith("CX")]
    slots = set(cx) | {k + 1 for k in cx}
    for k, (a, b) in enumerate(zip(orig, new)):
        if k not in slots and a != b:
            return False, f"line {k} changed: only CX layers may move"
    canon = lambda ln: (ln.split()[0], tuple(sorted(zip(ln.split()[1::2], ln.split()[2::2]))))
    for j in range(0, len(cx), 4):
        block = cx[j:j + 4]
        if sorted((canon(orig[k]), canon(orig[k + 1])) for k in block) != \
                sorted((canon(new[k]), canon(new[k + 1])) for k in block):
            return False, "CX layers were edited, not just reordered within a round"
        if any(canon(new[k])[1] != canon(new[k + 1])[1] for k in block):
            return False, "a DEPOLARIZE2 line no longer follows its CX line"
    try:
        got.detector_error_model(decompose_errors=True)
    except ValueError as e:
        return False, f"detectors are not deterministic: {str(e)[:100]}"
    d = len(got.shortest_graphlike_error())
    if d != params["distance"]:
        return False, f"circuit-level distance is {d}"
    return True, "repaired"


def exact_tuple(got, expected, params):
    """A tuple of exact answers; params["kinds"] gives "int" or "float" for each entry."""
    try:
        got = list(got)
        if len(got) != len(params["kinds"]):
            return False, f"expected {len(params['kinds'])} values"
        for g, e, kind in zip(got, expected, params["kinds"]):
            if kind == "int":
                if isinstance(g, bool) or int(g) != g or int(g) != int(e):
                    return False, "wrong value"
            elif kind == "list":
                if [int(x) for x in g] != [int(x) for x in e]:
                    return False, "wrong value"
            elif not math.isclose(float(g), float(e), rel_tol=1e-6, abs_tol=0.0):
                return False, "wrong value"
    except (TypeError, ValueError):
        return False, "wrong type"
    return True, "exact match"


def decoder_rate(decoder, params, seed: int = 20261218) -> float:
    c = eval(params["circuit"], {"stim": stim})  # expression comes from the task file, not the candidate
    det, obs = c.compile_detector_sampler(seed=seed).sample(params["shots"], separate_observables=True)
    pred = np.asarray(decoder(det.copy()))
    k = params.get("observables", 1)
    if k == 1:  # one observable: predict observable 0
        if pred.ndim == 2 and pred.shape[1] == 1:
            pred = pred[:, 0]
        if pred.shape != (params["shots"],):
            raise ValueError(f"decoder returned shape {pred.shape}")
        return float((pred.astype(bool) != obs[:, 0]).mean())
    if pred.shape != (params["shots"], k):  # several: a shot fails if any prediction is wrong
        raise ValueError(f"decoder returned shape {pred.shape}")
    return float((pred.astype(bool) != obs[:, :k]).any(axis=1).mean())


def decoder_bound(got, expected, params):
    """solve() returns a decoder; its logical error rate on the checker's own samples must be low enough."""
    if not callable(got):
        return False, "solve() did not return a function"
    try:
        r = decoder_rate(got, params)
    except Exception as e:  # noqa: BLE001  any failure of the candidate's decoder is a fail
        return False, f"decoder failed: {str(e)[:100]}"
    return r <= params["max_rate"], f"logical error rate {r:.5f} (limit {params['max_rate']})"


CHECKERS = {f.__name__: f for f in (circuit_matches, handbuilt, exact, rate, rate_pair, ratio, band, sinter_table, fixed,
                                    dem_matches, reordered, exact_tuple, decoder_bound)}
