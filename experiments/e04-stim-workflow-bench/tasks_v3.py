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
    return T
