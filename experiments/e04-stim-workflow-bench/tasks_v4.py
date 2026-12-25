"""StimBench version 4 task definitions: decoders for unusual settings, graded against a bound.

Version 3 (20 tasks, 18 December 2026) showed that exact-answer computations no longer separate
models: default, Sonnet 5.5 and Haiku 5.5 all passed 11 of its 14 new tasks. The two tasks that did
separate them (dec-3, dec-4) asked for a decoder in a setting where the standard tool, matching on
the decomposed error model, is not good enough. Version 4 is more of that kind:

  dec-5  d=3 surface code with Y-dominated data noise: needs maximum likelihood; correlated matching
         is not enough.
  dec-6  two Steane blocks joined by transversal CNOTs: predict both observables at once.
  dec-7  d=5 colour code with 5 rounds (45 detectors, too many for a lookup table): needs a
         hypergraph decoder such as BP+OSD.
  dec-8  repetition code whose real noise differs from its annotation: learn the noise from 200,000
         sampled shots.
  dec-9  d=5 surface code with Y-dominated noise: plain matching fails, correlated matching passes.

Each bound sits between the reference decoder and the plausible wrong one, at least 5 standard
errors from both on the checker's own shots. `run.py --suite v4 --self-test` checks that.
Frozen input for dec-8: v4_data/drift_*.stim and drift_train.b8 (v4_data/make_data.py).
"""
from __future__ import annotations

import textwrap
from pathlib import Path

from tasks import Task
from tasks_v3 import DEM_ROWS, WHT, _code

DATA = Path(__file__).resolve().parent / "v4_data"


def _biased(d: int, p_y: float) -> str:
    return (f'stim.Circuit(str(stim.Circuit.generated("surface_code:rotated_memory_x", distance={d}, rounds={d}, '
            f'after_clifford_depolarization=0.001, before_round_data_depolarization={p_y}, '
            f'before_measure_flip_probability=0.002)).replace("DEPOLARIZE1({p_y})", '
            f'"PAULI_CHANNEL_1({p_y / 40:g}, {p_y}, {p_y / 40:g})"))')


BIAS_D3 = _biased(3, 0.01)
BIAS_D5 = _biased(5, 0.006)
COLOR_D5R5 = ('stim.Circuit.generated("color_code:memory_xyz", distance=5, rounds=5, '
              'after_clifford_depolarization=0.002, before_round_data_depolarization=0.002, '
              'before_measure_flip_probability=0.002, after_reset_flip_probability=0.002)')

# Check matrix, observable matrix and priors of a (not decomposed) detector error model, for BP+OSD.
DEM_MATS = _code('''
    def dem_mats(dem):
        cols, obs, probs = [], [], []
        for inst in dem.flattened():
            if inst.type == "error":
                ts = inst.targets_copy()
                cols.append([t.val for t in ts if t.is_relative_detector_id()])
                obs.append([t.val for t in ts if t.is_logical_observable_id()])
                probs.append(inst.args_copy()[0])
        H = np.zeros((dem.num_detectors, len(cols)), dtype=np.uint8)
        L = np.zeros((dem.num_observables, len(cols)), dtype=np.uint8)
        for j, (d, o) in enumerate(zip(cols, obs)):
            for i in d:
                H[i, j] ^= 1
            for i in o:
                L[i, j] ^= 1
        return H, L, probs
''')


def _bposd(circuit_expr: str, columns: str) -> str:
    return _code('''
    import numpy as np
    import stim
    from ldpc import BpOsdDecoder
    from scipy.sparse import csc_matrix
    ''') + DEM_MATS + _code(f'''

    def solve():
        c = {circuit_expr}
        H, L, probs = dem_mats(c.detector_error_model())
        bp = BpOsdDecoder(csc_matrix(H), error_channel=probs, max_iter=30, bp_method="minimum_sum",
                          osd_method="osd_cs", osd_order=5)

        def decode(dets):
            out = np.array([(L @ bp.decode(np.asarray(s, dtype=np.uint8))) % 2 for s in dets], dtype=bool)
            return out{columns}
        return decode
''')


def _matching(circuit_expr: str, columns: str, correlated: bool = False) -> str:
    flag = ", enable_correlations=True" if correlated else ""
    return _code(f'''
    import pymatching
    import stim

    def solve():
        c = {circuit_expr}
        dem = c.detector_error_model(decompose_errors=True, ignore_decomposition_failures=True)
        m = pymatching.Matching.from_detector_error_model(dem{flag})

        def decode(dets):
            return m.decode_batch(dets{flag}){columns}
        return decode
''')


# dec-5: maximum likelihood by lookup table (24 detectors), as in dec-3.
BIAS3_REF = _code('''
    import numpy as np
    import stim
    ''') + DEM_ROWS + WHT + _code(f'''

    def solve():
        c = {BIAS_D3}
        p = joint(c.detector_error_model())
        table = p[:, 1] > p[:, 0]
        weights = 1 << np.arange(c.num_detectors, dtype=np.int64)

        def decode(dets):
            return table[(np.asarray(dets, dtype=np.int64) * weights).sum(axis=1)]
        return decode
''')
BIAS3_WRONG = _matching(BIAS_D3, "[:, 0]", correlated=True)

STEANE2_EXPR = "stim.Circuit(CIRCUIT)"
STEANE2_REF = _bposd(STEANE2_EXPR, "")
STEANE2_WRONG = _matching(STEANE2_EXPR, "")

COLOR_REF = _bposd(COLOR_D5R5, "[:, 0]")
COLOR_WRONG = _matching(COLOR_D5R5, "[:, 0]")

BIAS5_REF = _matching(BIAS_D5, "[:, 0]", correlated=True)
BIAS5_WRONG = _matching(BIAS_D5, "[:, 0]")

# dec-8: fit every edge of the annotated matching graph from detector correlations in the data.
DRIFT_REF = _code('''
    import numpy as np
    import pymatching
    import stim

    def solve():
        c = stim.Circuit(CIRCUIT)
        n = c.num_detectors
        shots = stim.read_shot_data_file(path=TRAIN_PATH, format="b8", num_detectors=n, num_observables=1)
        x = shots[:, :n].astype(np.float64)
        E, EE = x.mean(axis=0), x.T @ x / len(x)
        edges = {}
        for inst in c.detector_error_model(decompose_errors=True).flattened():
            if inst.type != "error":
                continue
            parts = [[]]
            for t in inst.targets_copy():
                if t.is_separator():
                    parts.append([])
                else:
                    parts[-1].append(t)
            for part in parts:
                key = tuple(sorted(t.val for t in part if t.is_relative_detector_id()))
                edges[key] = sum(t.is_logical_observable_id() for t in part) % 2 == 1
        prob = {}
        for e in edges:
            if len(e) == 2:
                i, j = e
                num = EE[i, j] - E[i] * E[j]
                den = 1 - 2 * E[i] - 2 * E[j] + 4 * EE[i, j]
                prob[e] = 0.5 - 0.5 * np.sqrt(max(1e-12, 1 - 4 * num / den))
        for e in edges:
            if len(e) == 1:
                i, rest = e[0], 1.0
                for f, q in list(prob.items()):
                    if len(f) == 2 and i in f:
                        rest *= 1 - 2 * q
                prob[e] = 0.5 - 0.5 * (1 - 2 * E[i]) / rest
        m = pymatching.Matching()
        for e, flips in edges.items():
            q = min(0.49, max(1e-6, prob[e]))
            ids = {0} if flips else set()
            if len(e) == 2:
                m.add_edge(e[0], e[1], fault_ids=ids, weight=np.log((1 - q) / q), error_probability=q)
            else:
                m.add_boundary_edge(e[0], fault_ids=ids, weight=np.log((1 - q) / q), error_probability=q)

        def decode(dets):
            return m.decode_batch(dets)[:, 0]
        return decode
''')
DRIFT_WRONG = _matching("stim.Circuit(CIRCUIT)", "[:, 0]")


def build() -> list[Task]:
    T: list[Task] = []
    steane2 = str(_steane2_circuit())
    annotated = (DATA / "drift_annotated.stim").read_text()
    real = (DATA / "drift_real.stim").read_text()
    train = str(DATA / "drift_train.b8")

    def add(tid, family, level, prompt, reference, wrong, check, params=None, *, timeout=300.0, consts=None,
            data=None):
        text = textwrap.dedent(prompt).strip()
        if data:
            text += "\n\n" + data.rstrip("\n")
        T.append(Task(id=tid, family=family, level=level, prompt=text, reference=reference, check=check,
                      params=params or {}, wrong=wrong, timeout=timeout, consts=consts or {},
                      module="tasks_v4"))

    one = ("solve() must return a decoder: a function that takes a numpy bool array of detector outcomes with "
           "shape (shots, number of detectors) and returns a bool array of shape (shots,) predicting "
           "observable 0.")

    add("dec-5", "dec", 5, f"""
        Let c = {BIAS_D3}.
        Its data qubits suffer mostly Y errors. {one} The checker samples 300,000 shots of c with its own seed
        and needs the decoder's logical error rate to be at most 0.0070. solve() and the decoding together
        must finish within 120 seconds.""",
        BIAS3_REF, BIAS3_WRONG, "decoder_bound", {"circuit": BIAS_D3, "shots": 300_000, "max_rate": 0.0070})

    add("dec-6", "dec", 5, """
        The circuit below, given to you as the string constant CIRCUIT (already defined at the top of
        solution.py), holds two Steane [[7,1,3]] blocks joined by transversal CNOTs between rounds, and has two
        observables. solve() must return a decoder: a function that takes a numpy bool array of detector
        outcomes with shape (shots, number of detectors) and returns a bool array of shape (shots, 2)
        predicting both observables. A shot fails if either prediction is wrong. The checker samples 60,000
        shots with its own seed and needs a failure rate of at most 0.060. The packages ldpc and scipy are
        installed as well. solve() and the decoding together must finish within 300 seconds.""",
        STEANE2_REF, STEANE2_WRONG, "decoder_bound",
        {"circuit": f"stim.Circuit({steane2!r})", "shots": 60_000, "max_rate": 0.060, "observables": 2},
        consts={"CIRCUIT": steane2}, data=steane2)

    add("dec-7", "dec", 5, f"""
        Let c = {COLOR_D5R5}.
        {one} The checker samples 40,000 shots of c with its own seed and needs the decoder's logical error
        rate to be at most 0.016. The packages ldpc and scipy are installed as well. solve() and the
        decoding together must finish within 300 seconds.""",
        COLOR_REF, COLOR_WRONG, "decoder_bound", {"circuit": COLOR_D5R5, "shots": 40_000, "max_rate": 0.016})

    add("dec-8", "dec", 5, f"""
        The circuit below, given to you as the string constant CIRCUIT (already defined at the top of
        solution.py), is a repetition code memory as annotated by its designers, but the real device's noise
        differs from the annotation in ways nobody wrote down. TRAIN_PATH (also defined) is the path of a
        stim b8 file with 200,000 shots sampled from the real device: each shot has the circuit's detectors
        followed by observable 0 (read it with stim.read_shot_data_file). {one} The checker samples 300,000
        fresh shots from the real device with its own seed and needs a logical error rate of at most 0.0036.
        solve() and the decoding together must finish within 120 seconds.""",
        DRIFT_REF, DRIFT_WRONG, "decoder_bound",
        {"circuit": f"stim.Circuit({real!r})", "shots": 300_000, "max_rate": 0.0036},
        consts={"CIRCUIT": annotated, "TRAIN_PATH": train}, data=annotated)

    add("dec-9", "dec", 4, f"""
        Let c = {BIAS_D5}.
        Its data qubits suffer mostly Y errors. {one} The checker samples 300,000 shots of c with its own seed
        and needs the decoder's logical error rate to be at most 0.0015. solve() and the decoding together
        must finish within 120 seconds.""",
        BIAS5_REF, BIAS5_WRONG, "decoder_bound", {"circuit": BIAS_D5, "shots": 300_000, "max_rate": 0.0015})

    return T


def _steane2_circuit():
    import tasks_v3

    ns: dict = {}
    exec(tasks_v3.STEANE2_REF, ns)  # the two-Steane circuit of v3's code-5 / code-6
    return ns["solve"]()
