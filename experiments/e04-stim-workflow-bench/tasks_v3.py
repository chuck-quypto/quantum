"""StimBench version 3 task definitions.

Version 2 (17 tasks) was solved 17 of 17 by a bare model (Fable 5.2, 15 December 2026).
Version 3 aims for headroom: each task needs a method a one-shot answer is likely to
get wrong, not just careful bookkeeping.

  ml-1     exact failure rate of the optimal (maximum-likelihood) decoder on a 219-mechanism
           model. 2^219 error patterns; the known route is a Walsh-Hadamard transform over
           2^25 syndrome-and-observable states.
  count-1  exact number and total probability of minimum-weight undetectable logical errors.
  dec-3    write a decoder for a colour code that beats decomposed matching by a wide margin.
  noise-4  SI1000-style noise after converting CX to H-CZ-H, with layer-dependent idle noise.
  dist-1   true circuit distance of a circuit whose shortcut uses a hyperedge error.
  code-5   two Steane blocks with transversal CNOTs between rounds; detectors must follow the
           stabilizers through the CNOTs.

As in version 2, every task has a reference, a plausible wrong solution and a checker, and
`run.py --suite v3 --self-test` requires the reference to pass and the wrong solution and an
empty answer to fail. Frozen input: v3_data/correlated_d5.stim (v3_data/make_data.py).
"""
from __future__ import annotations

import textwrap
from pathlib import Path

from tasks import Task

DATA = Path(__file__).resolve().parent / "v3_data"


def _code(s: str) -> str:
    return textwrap.dedent(s).lstrip("\n")


SURFACE_D3 = ('stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3, '
              'after_clifford_depolarization={p}, before_round_data_depolarization={p}, '
              'before_measure_flip_probability={p}, after_reset_flip_probability={p})')
COLOR_D5 = ('stim.Circuit.generated("color_code:memory_xyz", distance=5, rounds=2, '
            'after_clifford_depolarization=0.003, before_round_data_depolarization=0.003, '
            'before_measure_flip_probability=0.003, after_reset_flip_probability=0.003)')

# Shared helper: a detector error model as (probability, bitmask) rows. Bit 0 is observable 0,
# bit k+1 is detector k.
DEM_ROWS = '''
def dem_rows(dem):
    rows = []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p, m = inst.args_copy()[0], 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                m ^= 1 << (t.val + 1)
            elif t.is_logical_observable_id():
                m ^= 1
        rows.append((p, m))
    return rows
'''

WHT = '''
def wht(v):
    n, h = v.size.bit_length() - 1, 1
    for _ in range(n):
        v = v.reshape(-1, 2, h)
        a = v[:, 0, :].copy()
        v[:, 0, :] += v[:, 1, :]
        v[:, 1, :] = a - v[:, 1, :]
        h *= 2
    return v.reshape(-1)


def joint(dem):
    """P[s, l]: probability of detector pattern s with observable value l, exactly."""
    n = 1 << (dem.num_detectors + 1)
    c = np.zeros(n)
    for p, m in dem_rows(dem):
        c[m] += np.log1p(-2 * p)
    # Fourier transform of the error distribution: prod over mechanisms of (1 - 2p)^(k.m odd)
    f = np.exp((c.sum() - wht(c)) / 2)
    return (wht(f) / n).reshape(-1, 2)
'''

# ---------------------------------------------------------------------------------------------
# ml-1
# ---------------------------------------------------------------------------------------------
ML_P = 0.004
ML_REF = _code('''
    import numpy as np
    import stim
    ''') + DEM_ROWS + WHT + _code(f'''

    def solve():
        c = {SURFACE_D3.format(p=ML_P)}
        p = joint(c.detector_error_model())
        return float(1 - p.max(axis=1).sum())
''')
# Plausible but wrong: estimate it by sampling with the best available decoder (correlated matching).
ML_WRONG = _code(f'''
    import numpy as np
    import pymatching
    import stim

    def solve():
        c = {SURFACE_D3.format(p=ML_P)}
        m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True),
                                                          enable_correlations=True)
        det, obs = c.compile_detector_sampler(seed=1).sample(2_000_000, separate_observables=True)
        return float((m.decode_batch(det, enable_correlations=True)[:, 0] != obs[:, 0]).mean())
''')

# ---------------------------------------------------------------------------------------------
# count-1
# ---------------------------------------------------------------------------------------------
COUNT_P = 0.001
COUNT_REF = _code('''
    import stim
    ''') + DEM_ROWS + _code(f'''

    def solve():
        c = {SURFACE_D3.format(p=COUNT_P)}
        rows = dem_rows(c.detector_error_model())
        masks = [m for _, m in rows]
        assert 1 not in masks and not any((m ^ 1) in set(masks) for m in masks)  # nothing of weight 1 or 2
        where = {{}}
        for i, m in enumerate(masks):
            where.setdefault(m, []).append(i)
        count, total = 0, 0.0
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                for k in where.get(masks[i] ^ masks[j] ^ 1, []):
                    if k > j:
                        count += 1
                        total += rows[i][0] * rows[j][0] * rows[k][0]
        return count, total
''')
# Plausible but wrong: works on the decomposed model, whose graphlike pieces are not independent mechanisms.
COUNT_WRONG = _code(f'''
    import stim

    def solve():
        c = {SURFACE_D3.format(p=COUNT_P)}
        rows = []
        for inst in c.detector_error_model(decompose_errors=True).flattened():
            if inst.type != "error":
                continue
            m = 0
            for t in inst.targets_copy():
                if t.is_separator():
                    rows.append((inst.args_copy()[0], m)); m = 0
                elif t.is_relative_detector_id():
                    m ^= 1 << (t.val + 1)
                elif t.is_logical_observable_id():
                    m ^= 1
            rows.append((inst.args_copy()[0], m))
        masks = [m for _, m in rows]
        where = {{}}
        for i, m in enumerate(masks):
            where.setdefault(m, []).append(i)
        count, total = 0, 0.0
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                for k in where.get(masks[i] ^ masks[j] ^ 1, []):
                    if k > j:
                        count += 1
                        total += rows[i][0] * rows[j][0] * rows[k][0]
        return count, total
''')

# ---------------------------------------------------------------------------------------------
# dec-3
# ---------------------------------------------------------------------------------------------
DEC3_REF = _code('''
    import numpy as np
    import stim
    ''') + DEM_ROWS + WHT + _code(f'''

    def solve():
        c = {COLOR_D5}
        p = joint(c.detector_error_model())
        table = p[:, 1] > p[:, 0]
        weights = 1 << np.arange(c.num_detectors, dtype=np.int64)

        def decode(dets):
            return table[(np.asarray(dets, dtype=np.int64) * weights).sum(axis=1)]
        return decode
''')
# Plausible but wrong: matching on the decomposed model, which works for surface codes but not here.
DEC3_WRONG = _code(f'''
    import pymatching
    import stim

    def solve():
        c = {COLOR_D5}
        m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))

        def decode(dets):
            return m.decode_batch(dets)[:, 0]
        return decode
''')

# ---------------------------------------------------------------------------------------------
# noise-4
# ---------------------------------------------------------------------------------------------
SI_BASE = 'stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=3)'
SI_REF = _code(f'''
    import stim

    P = 0.002
    NON_GATES = ("DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS")

    def solve(measure_layer_idle=2 * P):
        base = {SI_BASE}.flattened()
        qubits = set(base.get_final_qubit_coordinates())
        segs = [[]]
        for inst in base:
            if inst.name == "TICK":
                segs.append([])
            else:
                segs[-1].append(inst)
        layers = []
        for seg in segs:
            if any(i.name == "CX" for i in seg):
                pairs = [t.value for i in seg for t in i.targets_copy()]
                h = stim.CircuitInstruction("H", pairs[1::2])
                layers += [[h], [stim.CircuitInstruction("CZ", pairs)], [h]]
            else:
                layers.append(seg)
        out = stim.Circuit()
        for k, layer in enumerate(layers):
            busy, slow = set(), False
            for inst in layer:
                n = inst.name
                qs = [t.value for t in inst.targets_copy() if t.is_qubit_target]
                if n in ("M", "MR"):
                    out.append("X_ERROR", qs, 5 * P)
                if n == "MX":
                    out.append("Z_ERROR", qs, 5 * P)
                out.append(inst)
                if n in ("R", "MR"):
                    out.append("X_ERROR", qs, 2 * P)
                if n == "RX":
                    out.append("Z_ERROR", qs, 2 * P)
                if n == "CZ":
                    out.append("DEPOLARIZE2", qs, P)
                if n == "H":
                    out.append("DEPOLARIZE1", qs, P / 10)
                if n in ("M", "MR", "MX", "R", "RX"):
                    slow = True
                if n not in NON_GATES:
                    busy |= set(qs)
            last = k == len(layers) - 1
            idle = sorted(qubits - busy)
            if idle and not last:
                out.append("DEPOLARIZE1", idle, measure_layer_idle if slow else P / 10)
            if not last:
                out.append("TICK")
        return out
''')
# Plausible but wrong: one idle rate everywhere, missing the stronger idle noise during measurement and reset.
SI_WRONG = SI_REF.replace("def solve(measure_layer_idle=2 * P):", "def solve(measure_layer_idle=P / 10):")

# ---------------------------------------------------------------------------------------------
# dist-1
# ---------------------------------------------------------------------------------------------
DIST_REF = _code('''
    import stim

    def solve():
        c = stim.Circuit(CIRCUIT)
        err = c.search_for_undetectable_logical_errors(
            dont_explore_detection_event_sets_with_size_above=9999,
            dont_explore_edges_with_degree_above=9999,
            dont_explore_edges_increasing_symptom_degree=False)
        return len(err)
''')
# Plausible but wrong: the graphlike search, which cannot use an error that flips three or more detectors.
DIST_WRONG = _code('''
    import stim

    def solve():
        c = stim.Circuit(CIRCUIT)
        return len(c.shortest_graphlike_error(ignore_ungraphlike_errors=True))
''')

# ---------------------------------------------------------------------------------------------
# code-5
# ---------------------------------------------------------------------------------------------
STEANE2_REF = _code('''
    import stim

    SUPPORTS = [[0, 1, 2, 3], [1, 2, 4, 5], [2, 3, 5, 6]]

    def mpp(c, basis, block, p):
        f = stim.target_x if basis == "X" else stim.target_z
        for s in SUPPORTS:
            t = []
            for q in s:
                t += [f(7 * block + q), stim.target_combiner()]
            c.append("MPP", t[:-1], p)

    def solve(follow_cnot=True):
        c = stim.Circuit()
        c.append("R", range(14))
        # record layout of one round (12 results): ZA0..2, XA0..2, ZB0..2, XB0..2
        ZA, XA, ZB, XB = 0, 3, 6, 9
        for r in range(3):
            if r > 0:
                c.append("CX", [q for i in range(7) for q in (i, 7 + i)])
                c.append("DEPOLARIZE2", [q for i in range(7) for q in (i, 7 + i)], 0.01)
            c.append("DEPOLARIZE1", range(14), 0.01)
            mpp(c, "Z", 0, 0.005); mpp(c, "X", 0, 0.005); mpp(c, "Z", 1, 0.005); mpp(c, "X", 1, 0.005)
            now = lambda off, k: stim.target_rec(-12 + off + k)
            old = lambda off, k: stim.target_rec(-24 + off + k)
            for k in range(3):
                if r == 0:
                    c.append("DETECTOR", [now(ZA, k)])
                    c.append("DETECTOR", [now(ZB, k)])
                    continue
                # Through CX A->B: Z_A is unchanged, Z_B picks up Z_A, X_A picks up X_B, X_B is unchanged.
                c.append("DETECTOR", [now(ZA, k), old(ZA, k)])
                c.append("DETECTOR", [now(ZB, k), old(ZB, k)] + ([old(ZA, k)] if follow_cnot else []))
                c.append("DETECTOR", [now(XA, k), old(XA, k)] + ([old(XB, k)] if follow_cnot else []))
                c.append("DETECTOR", [now(XB, k), old(XB, k)])
        c.append("M", range(14))
        for b, off in ((0, ZA), (1, ZB)):
            for k, s in enumerate(SUPPORTS):
                c.append("DETECTOR", [stim.target_rec(-14 + 7 * b + q) for q in s] + [stim.target_rec(-26 + off + k)])
        for b in range(2):
            c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-14 + 7 * b + q) for q in range(7)], b)
        return c
''')
# Plausible but wrong: compares every stabilizer with its own previous value, ignoring the CNOTs.
STEANE2_WRONG = STEANE2_REF.replace("def solve(follow_cnot=True):", "def solve(follow_cnot=False):")

# =============================================================================================
# Second batch (18 December 2026, afternoon): 14 more tasks, to make version 3 twenty tasks.
# =============================================================================================

SURF4 = SURFACE_D3.format(p=0.004)
SURF2 = SURFACE_D3.format(p=0.002)

UNDET_REF = _code('''
    import numpy as np
    import stim
    ''') + DEM_ROWS + WHT + _code(f'''

    def solve():
        c = {SURF4}
        return float(joint(c.detector_error_model())[0, 1])
''')
# Plausible but wrong: the leading-order estimate, summing only over sets of three mechanisms.
UNDET_WRONG = COUNT_REF.replace("p=0.001", "p=0.004").replace("    return count, total", "    return total")

MISMATCH_REF = _code('''
    import numpy as np
    import stim
    ''') + DEM_ROWS + WHT + _code(f'''

    def solve():
        true = joint(({SURF4}).detector_error_model())
        assumed = joint(({SURF2}).detector_error_model())
        guess = (assumed[:, 1] > assumed[:, 0]).astype(int)
        return float(true[np.arange(len(guess)), 1 - guess].sum())
''')
# Plausible but wrong: the failure rate of the decoder that knows the true noise.
MISMATCH_WRONG = ML_REF

ML_SI_REF = _code('''
    import numpy as np
    import stim
    ''') + DEM_ROWS + WHT + _code('''

    def solve():
        p = joint(stim.Circuit(CIRCUIT).detector_error_model())
        return float(1 - p.max(axis=1).sum())
''')
ML_SI_WRONG = _code('''
    import pymatching
    import stim

    def solve():
        c = stim.Circuit(CIRCUIT)
        m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
        det, obs = c.compile_detector_sampler(seed=1).sample(2_000_000, separate_observables=True)
        return float((m.decode_batch(det)[:, 0] != obs[:, 0]).mean())
''')

COUNT_X_REF = COUNT_REF.replace(f"    c = {SURFACE_D3.format(p=COUNT_P)}", "    c = stim.Circuit(CIRCUIT)")
COUNT_X_WRONG = COUNT_WRONG.replace(f"    c = {SURFACE_D3.format(p=COUNT_P)}", "    c = stim.Circuit(CIRCUIT)")
assert "CIRCUIT" in COUNT_X_REF and "CIRCUIT" in COUNT_X_WRONG

PM_EXACT_BODY = '''
def pm_exact(c):
    dem = c.detector_error_model()
    p = joint(dem)
    m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
    n_det, fail, chunk = dem.num_detectors, 0.0, 1 << 20
    for s0 in range(0, 1 << n_det, chunk):
        s = np.arange(s0, min(s0 + chunk, 1 << n_det), dtype=np.int64)
        dets = ((s[:, None] >> np.arange(n_det)) & 1).astype(np.uint8)
        pred = m.decode_batch(dets)[:, 0]
        fail += np.where(pred == 1, p[s, 0], p[s, 1]).sum()
    return float(fail)
'''
PM_REF = _code('''
    import numpy as np
    import pymatching
    import stim
    ''') + DEM_ROWS + WHT + PM_EXACT_BODY + _code(f'''

    def solve():
        return pm_exact({SURF4})
''')
PM_WRONG = _code(f'''
    import pymatching
    import stim

    def solve():
        c = {SURF4}
        m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
        det, obs = c.compile_detector_sampler(seed=1).sample(2_000_000, separate_observables=True)
        return float((m.decode_batch(det)[:, 0] != obs[:, 0]).mean())
''')
RARE_P = 0.0002
RARE_REF = PM_REF.replace(f"pm_exact({SURF4})", f"pm_exact({SURFACE_D3.format(p=RARE_P)})")
RARE_WRONG = PM_WRONG.replace(f"c = {SURF4}", f"c = {SURFACE_D3.format(p=RARE_P)}")

HERALD_REF = _code('''
    import numpy as np
    import stim
    ''') + DEM_ROWS + WHT + _code('''

    def solve():
        c = stim.Circuit(CIRCUIT)
        p = joint(c.detector_error_model(approximate_disjoint_errors=True))
        table = p[:, 1] > p[:, 0]
        weights = 1 << np.arange(c.num_detectors, dtype=np.int64)

        def decode(dets):
            return table[(np.asarray(dets, dtype=np.int64) * weights).sum(axis=1)]
        return decode
''')
# Plausible but wrong: matching on the syndrome detectors only, ignoring the heralds.
HERALD_WRONG = _code('''
    import numpy as np
    import pymatching
    import stim

    def solve():
        c = stim.Circuit(CIRCUIT)
        herald, left = [], 0
        for inst in c.flattened():
            if inst.name == "HERALDED_ERASE":
                left = len(inst.targets_copy())
            elif inst.name == "DETECTOR":
                herald.append(left > 0)
                left = max(0, left - 1)
        keep = [i for i, h in enumerate(herald) if not h]
        lines, skip = [], 0
        for ln in str(c).splitlines():
            if ln.startswith("HERALDED_ERASE"):
                skip = len(ln.split()) - 1
            elif skip and ln.startswith("DETECTOR"):
                skip -= 1
                continue
            lines.append(ln)
        bare = stim.Circuit("\\n".join(lines))
        m = pymatching.Matching.from_detector_error_model(
            bare.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True))

        def decode(dets):
            return m.decode_batch(np.asarray(dets)[:, keep])[:, 0]
        return decode
''')

REPEAT_DEM = """error(0.01) D0
error(0.02) D0 D1
error(0.005) D1 D2
error(0.003) D1 L0
REPEAT 999999 {
    shift_detectors 2
    error(0.01) D0
    error(0.02) D0 D1
    error(0.005) D1 D2
    error(0.003) D1 L0
}
shift_detectors 2
detector D0"""
REPEAT_REF = _code('''
    import itertools
    import math

    import numpy as np

    PROBS = {"a": 0.01, "b": 0.02, "c": 0.005, "d": 0.003}
    BLOCKS = 1_000_000

    def solve():
        # State: whether the previous block's "D1 D2" error flipped this block's first detector.
        t = np.zeros((2, 2))
        for s in (0, 1):
            for a, b, c, d in itertools.product((0, 1), repeat=4):
                pr = 1.0
                for bit, key in zip((a, b, c, d), "abcd"):
                    pr *= PROBS[key] if bit else 1 - PROBS[key]
                if (s ^ a ^ b) == 0 and (b ^ c ^ d) == 0:
                    t[s, c] += pr
        # v T^BLOCKS by repeated squaring, keeping a log scale
        v, log_scale, m, k = np.array([1.0, 0.0]), 0.0, t.copy(), BLOCKS
        m_log = 0.0
        while k:
            if k & 1:
                v = v @ m
                log_scale += m_log
                s = v.sum(); v /= s; log_scale += math.log(s)
            k >>= 1
            m = m @ m
            m_log *= 2
            s = m.max(); m /= s; m_log += math.log(s)
        return float(math.log(v[0]) + log_scale)
''')
# Plausible but wrong: treats each block on its own, ignoring that "D1 D2" reaches into the next block.
REPEAT_WRONG = _code('''
    import itertools
    import math

    PROBS = {"a": 0.01, "b": 0.02, "c": 0.005, "d": 0.003}

    def solve():
        ok = 0.0
        for a, b, c, d in itertools.product((0, 1), repeat=4):
            pr = 1.0
            for bit, key in zip((a, b, c, d), "abcd"):
                pr *= PROBS[key] if bit else 1 - PROBS[key]
            if (a ^ b) == 0 and (b ^ d) == 0 and c == 0:
                ok += pr
        return 1_000_000 * math.log(ok)
''')

FINDDET_REF = _code('''
    import numpy as np
    import stim

    def nullspace_gf2(a):
        a = a.copy() % 2
        rows, cols = a.shape
        pivots, r = [], 0
        for col in range(cols):
            hit = np.nonzero(a[r:, col])[0]
            if len(hit) == 0:
                continue
            k = r + hit[0]
            a[[r, k]] = a[[k, r]]
            for i in range(rows):
                if i != r and a[i, col]:
                    a[i] ^= a[r]
            pivots.append(col); r += 1
            if r == rows:
                break
        free = [c for c in range(cols) if c not in pivots]
        basis = []
        for f in free:
            v = np.zeros(cols, dtype=np.uint8); v[f] = 1
            for i, pc in enumerate(pivots):
                if a[i, f]:
                    v[pc] = 1
            basis.append(v)
        return basis

    def solve(final_detectors=True):
        c = stim.Circuit(CIRCUIT)
        noiseless = c.without_noise()
        rec = noiseless.compile_sampler(seed=5).sample(1024).astype(np.uint8)
        n = rec.shape[1]
        diffs = rec[1:] ^ rec[0]
        space = nullspace_gf2(diffs)  # every deterministic parity of measurement results
        obs = np.zeros(n, dtype=np.uint8)
        for inst in c.flattened():
            if inst.name == "OBSERVABLE_INCLUDE":
                for t in inst.targets_copy():
                    obs[n + t.value] ^= 1
        # Extend {observable} to a basis of the space, then drop the observable.
        chosen, rows = [], [obs.copy()]
        def rank(rs):
            return len(rs) - len(nullspace_gf2(np.array(rs).T)) if rs else 0
        for v in space:
            if rank(rows + [v]) == len(rows) + 1:
                rows.append(v); chosen.append(v)
        if not final_detectors:
            chosen = [v for v in chosen if not v[-9:].any()]
        out = c.copy()
        for v in chosen:
            out.append("DETECTOR", [stim.target_rec(int(i) - n) for i in np.nonzero(v)[0]])
        return out
''')
# Plausible but wrong: misses every detector that involves the final data measurements.
FINDDET_WRONG = FINDDET_REF.replace("def solve(final_detectors=True):", "def solve(final_detectors=False):")

FRAME_REF = _code('''
    import numpy as np
    import stim

    def solve(after=5):
        c = stim.Circuit(CIRCUIT).without_noise()
        out, ticks = stim.Circuit(), 0
        for inst in c:
            out.append(inst)
            if inst.name == "TICK":
                ticks += 1
                if ticks == after:
                    out.append("Y_ERROR", [10], 1.0)
        det, obs = out.compile_detector_sampler().sample(1, separate_observables=True)
        return [int(i) for i in np.nonzero(det[0])[0]], int(obs[0, 0])
''')
# Plausible but wrong: off by one TICK.
FRAME_WRONG = FRAME_REF.replace("def solve(after=5):", "def solve(after=4):")

XT_BASE = 'stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=2)'
XT_REF = _code(f'''
    import math

    import stim

    def solve(limit=2.0, exact=True):
        base = {XT_BASE}.flattened()
        xy = base.get_final_qubit_coordinates()
        out = stim.Circuit()
        for inst in base:
            out.append(inst)
            if inst.name != "CX":
                continue
            t = [x.value for x in inst.targets_copy()]
            out.append("DEPOLARIZE2", t, 0.001)
            targets = t[1::2]
            for i in range(len(targets)):
                for j in range(i + 1, len(targets)):
                    a, b = xy[targets[i]], xy[targets[j]]
                    dist = math.dist(a, b)
                    if (abs(dist - limit) < 1e-9) if exact else dist <= limit + 1e-9:
                        out.append("CORRELATED_ERROR", [stim.target_z(targets[i]), stim.target_z(targets[j])], 0.0005)
        return out
''')
# Plausible but wrong: "within distance 2" instead of "at distance exactly 2".
XT_WRONG = XT_REF.replace("def solve(limit=2.0, exact=True):", "def solve(limit=2.0, exact=False):")

OBS_REF = _code('''
    import stim

    def solve():
        dem = stim.Circuit(CIRCUIT).detector_error_model()
        dist = [1.0, 0.0, 0.0, 0.0]  # probability of (L0, L1) flip pattern, as index L0 + 2 L1
        for inst in dem.flattened():
            if inst.type != "error":
                continue
            p, m = inst.args_copy()[0], 0
            for t in inst.targets_copy():
                if t.is_logical_observable_id():
                    m ^= 1 << t.val
            if m:
                dist = [(1 - p) * dist[k] + p * dist[k ^ m] for k in range(4)]
        return dist[3], dist[1] + dist[2]
''')
# Plausible but wrong: treats the two observables as independent.
OBS_WRONG = _code('''
    import stim

    def solve():
        dem = stim.Circuit(CIRCUIT).detector_error_model()
        flip = [0.0, 0.0]
        for inst in dem.flattened():
            if inst.type != "error":
                continue
            p = inst.args_copy()[0]
            for t in inst.targets_copy():
                if t.is_logical_observable_id():
                    k = t.val
                    flip[k] = flip[k] * (1 - p) + (1 - flip[k]) * p
        return flip[0] * flip[1], flip[0] * (1 - flip[1]) + flip[1] * (1 - flip[0])
''')

HOOK_REF = _code('''
    import itertools

    import stim

    def pairs(line):
        t = line.split()[1:]
        return [(int(t[i]), int(t[i + 1])) for i in range(0, len(t), 2)]

    def swapped(lines, cx, anc, la, lb):
        lines = list(lines)
        for j in range(0, len(cx), 4):
            for off in (0, 1):
                ia, ib = cx[j + la] + off, cx[j + lb] + off
                head = lines[ia].split()[0]
                A, B = pairs(lines[ia]), pairs(lines[ib])
                ga = [p for p in A if anc in p]; gb = [p for p in B if anc in p]
                if len(ga) != 1 or len(gb) != 1:
                    return None
                A = [p for p in A if anc not in p] + gb; B = [p for p in B if anc not in p] + ga
                lines[ia] = head + " " + " ".join(f"{a} {b}" for a, b in A)
                lines[ib] = head + " " + " ".join(f"{a} {b}" for a, b in B)
        return lines

    def solve():
        c = stim.Circuit(CIRCUIT)
        lines = str(c.flattened()).splitlines()
        cx = [i for i, ln in enumerate(lines) if ln.startswith("CX")]
        ancillas = sorted({t.value for inst in c.flattened() if inst.name == "MR" for t in inst.targets_copy()})
        found = []
        for anc in ancillas:
            for la, lb in itertools.combinations(range(4), 2):
                new = swapped(lines, cx, anc, la, lb)
                if new is None:
                    continue
                try:
                    if len(stim.Circuit("\\n".join(new)).shortest_graphlike_error()) == 5:
                        found.append(anc)
                except ValueError:
                    pass
        assert len(set(found)) == 1, found
        return found[0]
''')
# Plausible but wrong: blames the ancilla measured by the first detector of the shortest logical error.
HOOK_WRONG = _code('''
    import stim

    def solve():
        c = stim.Circuit(CIRCUIT)
        err = c.detector_error_model(decompose_errors=True).shortest_graphlike_error()
        first = min(t.val for inst in err for t in inst.targets_copy() if t.is_relative_detector_id())
        # map detector -> the MR measurement it compares: the last record it uses
        meas = []
        for inst in c.flattened():
            if inst.name in ("MR", "M"):
                meas += [t.value for t in inst.targets_copy()]
            elif inst.name == "DETECTOR":
                if first == 0:
                    return meas[len(meas) + inst.targets_copy()[0].value]
                first -= 1
        return -1
''')

STEANE_ML_REF = _code('''
    import numpy as np
    import stim
    ''') + DEM_ROWS + WHT + _code('''

    def solve():
        p = joint(stim.Circuit(CIRCUIT).detector_error_model())
        return float(1 - p.max(axis=1).sum())
''')
# Plausible but wrong: the probability that the observable flips with no decoding at all.
STEANE_ML_WRONG = _code('''
    import stim

    def solve():
        flip = 0.0
        for inst in stim.Circuit(CIRCUIT).detector_error_model().flattened():
            if inst.type == "error" and any(t.is_logical_observable_id() for t in inst.targets_copy()):
                p = inst.args_copy()[0]
                flip = flip * (1 - p) + (1 - flip) * p
        return flip
''')


def build() -> list[Task]:
    T: list[Task] = []
    dist_circuit = (DATA / "correlated_d5.stim").read_text()

    def add(tid, family, level, prompt, reference, wrong, check, params=None, *, timeout=300.0, consts=None,
            data=None):
        text = textwrap.dedent(prompt).strip()
        if data:
            text += "\n\n" + data.rstrip("\n")
        T.append(Task(id=tid, family=family, level=level, prompt=text, reference=reference, check=check,
                      params=params or {}, wrong=wrong, timeout=timeout, consts=consts or {},
                      module="tasks_v3"))

    add("ml-1", "ml", 5, f"""
        Let c = {SURFACE_D3.format(p=ML_P)}.
        The maximum-likelihood decoder sees the detector outcomes of a shot and guesses the value of
        observable 0 that has the larger total probability given those outcomes, summed over every error
        pattern of c.detector_error_model() (mechanisms independent, each with its listed probability).
        solve() must return its exact failure probability as a float (to 1e-6 relative), not a sampled
        estimate.""",
        ML_REF, ML_WRONG, "exact", {"kind": "float"})

    add("count-1", "ml", 4, f"""
        Let c = {SURFACE_D3.format(p=COUNT_P)}
        and dem = c.detector_error_model() (not decomposed). Its circuit distance is 3: no set of one or two
        error mechanisms flips observable 0 while flipping no detector. solve() must return a pair
        (count, total): count is the number of distinct sets of exactly three error mechanisms of dem that
        together flip no detector and flip observable 0 (an int), and total is the sum, over those sets, of
        the product of the three mechanisms' probabilities (a float, to 1e-6 relative). This is the
        leading-order coefficient of the logical error rate.""",
        COUNT_REF, COUNT_WRONG, "exact_tuple", {"kinds": ["int", "float"]})

    add("dec-3", "dec", 5, f"""
        Let c = {COLOR_D5}.
        solve() must return a decoder: a function that takes a numpy bool array of detector outcomes with shape
        (shots, c.num_detectors) and returns a bool array of shape (shots,) predicting observable 0. The checker
        samples a few hundred thousand shots of c with its own seed and needs the decoder's logical error rate to
        be at most 0.0068. solve() and the decoding together must finish within 120 seconds.""",
        DEC3_REF, DEC3_WRONG, "decoder_bound",
        {"circuit": COLOR_D5, "shots": 300_000, "max_rate": 0.0068})

    add("noise-4", "noise", 5, f"""
        Let base = {SI_BASE} (no noise). Flatten it. First convert every CX layer to the CZ gate set: each
        TICK-delimited layer that contains CX gates (it contains nothing else) becomes three layers separated by
        TICKs: H on all CX targets, then CZ on the same (control, target) pairs in the same order, then H on all
        CX targets again. Do not merge or cancel H gates. Then add SI1000-style noise with p = 0.002, and
        nothing else:
        after each CZ, DEPOLARIZE2(p) on its pairs; after each H, DEPOLARIZE1(p/10) on its targets;
        before each M or MR, X_ERROR(5p) on its targets, and before each MX, Z_ERROR(5p);
        after each R or MR, X_ERROR(2p) on its targets, and after each RX, Z_ERROR(2p);
        idle noise: in every layer except the part after the last TICK, each qubit that has a QUBIT_COORDS entry
        and is not the target of any gate, reset or measurement in that layer gets DEPOLARIZE1, placed just
        before the TICK that ends the layer, with probability 2p if the layer contains any measurement or reset
        and p/10 otherwise.
        solve() must return the noisy circuit. It is checked by comparing its detector error model with the
        intended one.""",
        SI_REF, SI_WRONG, "dem_matches")

    add("dist-1", "dist", 4, """
        The circuit below (given to you as the string constant CIRCUIT, already defined at the top of
        solution.py) is a distance-5 surface code memory with some extra correlated errors. solve() must return,
        as an int, its circuit-level distance: the smallest number of error mechanisms in its detector error
        model that together flip no detector and flip observable 0. Every mechanism counts, whatever the number
        of detectors it flips.""",
        DIST_REF, DIST_WRONG, "exact", {"kind": "int"}, consts={"CIRCUIT": dist_circuit}, data=dist_circuit)

    add("code-5", "code", 5, """
        Without using stim.Circuit.generated, solve() must return a stim.Circuit with two Steane [[7,1,3]] code
        blocks, A on qubits 0 to 6 and B on qubits 7 to 13 (no ancillas). In each block the X and Z stabilizers
        both have supports [0, 1, 2, 3], [1, 2, 4, 5], [2, 3, 5, 6] (block B adds 7 to every index). Start with
        R on all fourteen qubits, then do 3 rounds. Before rounds 2 and 3 only, apply a transversal CNOT from A
        to B (CX i, 7+i for i = 0..6, in one CX instruction) followed by DEPOLARIZE2(0.01) on the same seven pairs.
        Each round: DEPOLARIZE1(0.01) on all fourteen qubits, then measure, each with its own MPP(0.005) and in
        this order, the three Z stabilizers of A, the three X stabilizers of A, the three Z stabilizers of B,
        the three X stabilizers of B. Declare a detector for every quantity that is deterministic without
        noise, so that every stabilizer measurement after round 1 and every Z stabilizer measurement in round 1
        appears in exactly one detector. Finish with M on all fourteen qubits, one detector per Z stabilizer of
        each block comparing the data parity with the last round, and two observables: observable 0 is the Z
        parity of all of A, observable 1 the Z parity of all of B.""",
        STEANE2_REF, STEANE2_WRONG, "handbuilt",
        {"detectors": 36, "observables": 2, "undetectable_weight": 3, "max_qubits": 14,
         "require": ["MPP", "CX", "DEPOLARIZE2"], "forbid": ["X_ERROR"], "ler_shots": 400_000})
    # ---- second batch ----------------------------------------------------------------------------
    ns: dict = {}
    exec(SI_REF, ns)
    si_circuit = str(ns["solve"]())
    ns = {}
    exec(STEANE2_REF, ns)
    steane2 = str(ns["solve"]())
    import tasks_v2
    ns = {}
    exec(tasks_v2.STEANE_REF, ns)
    steane1 = str(ns["solve"]())
    herald = (DATA / "herald_rep.stim").read_text()
    hook = (DATA / "hook_hidden.stim").read_text()
    no_det = (DATA / "no_detectors.stim").read_text()
    surface_text = str(eval(SURFACE_D3.format(p=0.001), {"stim": __import__("stim")}).flattened())

    add("undet-1", "ml", 4, f"""
        Let c = {SURF4}.
        solve() must return, as a float (to 1e-6 relative), the exact probability that a shot of
        c.detector_error_model() (mechanisms independent) flips observable 0 while flipping no detector at all:
        the rate of logical errors that no decoder could ever see.""",
        UNDET_REF, UNDET_WRONG, "exact", {"kind": "float"})

    add("ml-2", "ml", 5, f"""
        A decoder is built for c_assumed = {SURF2}:
        for each detector pattern it guesses the value of observable 0 that is more likely under
        c_assumed.detector_error_model() (guessing 0 on an exact tie). The errors actually come from
        c_true = {SURF4}. solve() must return the exact probability (a float, to 1e-6 relative) that this
        decoder's guess is wrong on a shot of c_true.detector_error_model().""",
        MISMATCH_REF, MISMATCH_WRONG, "exact", {"kind": "float"})

    add("ml-3", "ml", 5, """
        The circuit below is given to you as the string constant CIRCUIT, already defined at the top of
        solution.py. solve() must return the exact failure probability (a float, to 1e-6 relative) of the
        maximum-likelihood decoder for observable 0 on stim.Circuit(CIRCUIT).detector_error_model(): for each
        detector pattern it guesses the more probable value of the observable, summed over all error patterns.""",
        ML_SI_REF, ML_SI_WRONG, "exact", {"kind": "float"}, consts={"CIRCUIT": si_circuit}, data=si_circuit)

    add("ml-4", "ml", 4, """
        The circuit below (a Steane code memory built from MPP) is given to you as the string constant CIRCUIT,
        already defined at the top of solution.py. solve() must return the exact failure probability (a float,
        to 1e-6 relative) of the maximum-likelihood decoder for observable 0 on
        stim.Circuit(CIRCUIT).detector_error_model().""",
        STEANE_ML_REF, STEANE_ML_WRONG, "exact", {"kind": "float"}, consts={"CIRCUIT": steane1}, data=steane1)

    add("count-2", "ml", 4, """
        The circuit below is given to you as the string constant CIRCUIT, already defined at the top of
        solution.py. Let dem = stim.Circuit(CIRCUIT).detector_error_model() (not decomposed). No set of one or
        two of its error mechanisms flips observable 0 while flipping no detector. solve() must return a pair
        (count, total): the number of distinct sets of exactly three mechanisms that flip observable 0 and no
        detector (an int), and the sum over those sets of the product of their probabilities (a float, to 1e-6
        relative).""",
        COUNT_X_REF, COUNT_X_WRONG, "exact_tuple", {"kinds": ["int", "float"]},
        consts={"CIRCUIT": si_circuit}, data=si_circuit)

    add("pm-1", "dec", 5, f"""
        Let c = {SURF4}.
        Build m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
        and decode with m.decode_batch. solve() must return the exact probability (a float, to 1e-6 relative)
        that m's prediction of observable 0 is wrong, under c.detector_error_model() with independent
        mechanisms: not a sampled estimate.""",
        PM_REF, PM_WRONG, "exact", {"kind": "float"}, timeout=600)

    add("rare-1", "dec", 5, f"""
        Let c = {SURFACE_D3.format(p=RARE_P)}.
        Build m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True)).
        solve() must return m's logical error rate on c (the probability that its prediction of observable 0
        is wrong), as a float within 1% (relative) of the true value.""",
        RARE_REF, RARE_WRONG, "ratio", {"rel": 0.01}, timeout=600)

    add("dec-4", "dec", 4, """
        The circuit below, given to you as the string constant CIRCUIT (already defined at the top of
        solution.py), is a bit-flip repetition code with heralded erasures: each HERALDED_ERASE result has its
        own detector. solve() must return a decoder: a function that takes a numpy bool array of detector
        outcomes with shape (shots, number of detectors) and returns a bool array of shape (shots,) predicting
        observable 0. The checker samples a few hundred thousand shots with its own seed and needs a logical
        error rate of at most 0.0012. solve() and the decoding together must finish within 120 seconds.""",
        HERALD_REF, HERALD_WRONG, "decoder_bound",
        {"circuit": f"stim.Circuit({herald!r})", "shots": 300_000, "max_rate": 0.0012},
        consts={"CIRCUIT": herald}, data=herald)

    add("dem-3", "dem", 4, """
        Consider the detector error model below (stim format). It has a million blocks, and the error "D1 D2" in
        each block reaches into the next block's first detector; the final detector closes the last block.
        Mechanisms are independent. solve() must return the natural logarithm of the probability that no
        detector fires, as a float (to 1e-6 relative).""",
        REPEAT_REF, REPEAT_WRONG, "exact", {"kind": "float"}, data=REPEAT_DEM)

    add("fault-3", "fault", 4, """
        The circuit below, given to you as the string constant CIRCUIT (already defined at the top of
        solution.py), is a noisy distance-3 surface code X-basis memory with every DETECTOR removed (its
        observable is kept). solve() must return a stim.Circuit: the same circuit with DETECTOR instructions
        added (appended at the end is fine) and nothing else changed, declaring a complete set of independent detectors: every
        parity of measurement results that is deterministic without noise must be a product of your detectors
        and the observable, no detector may be a product of the others, and the observable must not be a
        product of detectors.""",
        FINDDET_REF, FINDDET_WRONG, "fixed",
        {"original": no_det, "detectors": 24, "independent": True},
        consts={"CIRCUIT": no_det}, data=no_det)

    add("fault-4", "fault", 3, """
        The circuit below, given to you as the string constant CIRCUIT (already defined at the top of
        solution.py), is a distance-3 surface code Z memory, flattened. Remove its noise and insert a single
        Y error on qubit 10 immediately after the 5th TICK instruction (counting from 1). solve() must return a
        pair: the sorted list of indices of the detectors this error flips, and 1 if it flips observable 0,
        else 0.""",
        FRAME_REF, FRAME_WRONG, "exact_tuple", {"kinds": ["list", "int"]},
        consts={"CIRCUIT": surface_text}, data=surface_text)

    add("noise-5", "noise", 4, f"""
        Let base = {XT_BASE} (no noise). Flatten it and add, and nothing else: after every CX instruction,
        DEPOLARIZE2(0.001) on that instruction's pairs; then, after that, for every unordered pair of CX gates in
        the same CX instruction whose target qubits sit at Euclidean distance exactly 2 according to
        base.get_final_qubit_coordinates(), one CORRELATED_ERROR(0.0005) applying Z to both target qubits.
        solve() must return the noisy circuit. It is checked by comparing its detector error model with the
        intended one.""",
        XT_REF, XT_WRONG, "dem_matches")

    add("code-6", "code", 4, """
        The circuit below, given to you as the string constant CIRCUIT (already defined at the top of
        solution.py), holds two Steane blocks joined by transversal CNOTs, with two observables. Without any
        decoding, solve() must return a pair of floats (to 1e-6 relative): the exact probability that both
        observables are flipped at the end of a shot, and the exact probability that exactly one of them is.""",
        OBS_REF, OBS_WRONG, "exact_tuple", {"kinds": ["float", "float"]},
        consts={"CIRCUIT": steane2}, data=steane2)

    add("fault-5", "fault", 5, """
        The circuit below, given to you as the string constant CIRCUIT (already defined at the top of
        solution.py), is a distance-5 surface code memory with its qubits relabelled and coordinates removed.
        In every round, exactly one measurement ancilla has two of its four CX gates (with their DEPOLARIZE2
        noise) swapped between CX layers, which lowers the circuit distance to 4. solve() must return that
        ancilla's qubit index as an int.""",
        HOOK_REF, HOOK_WRONG, "exact", {"kind": "int"}, consts={"CIRCUIT": hook}, data=hook)

    return T
