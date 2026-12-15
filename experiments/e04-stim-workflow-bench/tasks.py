"""StimBench task definitions.

Every task asks for a file `solution.py` that defines `solve()`. The checker imports
it in a subprocess and compares what `solve()` returns against numbers computed from
a reference solution, exactly where the answer is exact and within a stated
statistical tolerance where it is a Monte Carlo estimate.

Checks test returned numbers and circuit properties. None of them only tests that
the code ran.
"""
from __future__ import annotations

import textwrap
from dataclasses import dataclass, field

PREAMBLE = (
    "Write a Python file solution.py that defines a function solve() with no arguments. "
    "You may use stim, pymatching, sinter and numpy. solve() must finish within 120 seconds on 4 CPU cores."
)

BROKEN_422 = """\
R 0 1 2 3
MPP X0*X1*X2*X3 Z0*Z1*Z2*Z3
DETECTOR rec[-2]
DETECTOR rec[-1]
DEPOLARIZE1(0.01) 0 1 2 3
MPP X0*X1*X2*X3 Z0*Z1*Z2*Z3
DETECTOR rec[-2]
DETECTOR rec[-1] rec[-3]
M 0 1 2 3
DETECTOR rec[-1] rec[-2] rec[-3] rec[-4] rec[-5]
OBSERVABLE_INCLUDE(0) rec[-4] rec[-3]
"""

BROKEN_FINAL = """\
R 0 1 2 3 4
TICK
X_ERROR(0.02) 0 2 4
CX 0 1 2 3
TICK
CX 2 1 4 3
TICK
MR 1 3
DETECTOR(1, 0) rec[-2]
DETECTOR(3, 0) rec[-1]
X_ERROR(0.02) 0 2 4
M 0 2 4
OBSERVABLE_INCLUDE(0) rec[-1]
"""

DEM_SMALL = """\
error(0.1) D0 L0
error(0.1) D0 D1
error(0.05) D1 D2
error(0.2) D2 D3
error(0.1) D3
"""


@dataclass
class Task:
    id: str
    family: str
    level: int
    prompt: str
    reference: str  # complete solution.py
    check: str  # name of a checker in checkers.py
    params: dict = field(default_factory=dict)
    wrong: str = ""  # a plausible wrong solution.py the checker must reject (version 2)
    timeout: float = 300.0  # seconds the grader allows solve() to run
    consts: dict = field(default_factory=dict)  # string constants the grader defines at the top of the solution
    module: str = "tasks"  # module that defines this task, so the grading subprocess can rebuild it

    def full_prompt(self) -> str:
        return PREAMBLE + "\n\n" + textwrap.dedent(self.prompt).strip()


def _gen(task: str, d: int, r: int, p: float) -> str:
    return (f'stim.Circuit.generated("{task}", distance={d}, rounds={r}, after_clifford_depolarization={p}, '
            f"before_round_data_depolarization={p / 10:g}, before_measure_flip_probability={5 * p:g}, "
            f"after_reset_flip_probability={2 * p:g})")


def _uniform(task: str, d: int, r: int, p: float) -> str:
    return (f'stim.Circuit.generated("{task}", distance={d}, rounds={r}, after_clifford_depolarization={p}, '
            f"before_round_data_depolarization={p}, before_measure_flip_probability={p}, "
            f"after_reset_flip_probability={p})")


def _noise_words(p: float) -> str:
    return (f"two-qubit gate depolarization {p}, data-qubit depolarization before each round {p / 10:g}, "
            f"measurement flip probability {5 * p:g}, reset flip probability {2 * p:g}")


def build() -> list[Task]:
    T: list[Task] = []

    # ---- F1: build a standard memory experiment from a written noise specification
    for i, (code, basis, d, r, p) in enumerate([("surface", "z", 3, 3, 1e-3), ("surface", "x", 5, 5, 2e-3),
                                                ("surface", "z", 5, 10, 1e-3), ("repetition", "z", 7, 7, 4e-3)]):
        name = f"surface_code:rotated_memory_{basis}" if code == "surface" else "repetition_code:memory"
        what = (f"a rotated surface code memory experiment in the {basis.upper()} basis" if code == "surface"
                else "a repetition code memory experiment")
        T.append(Task(
            id=f"gen-{i + 1}", family="generate", level=1,
            prompt=f"""
            solve() must return a stim.Circuit for {what} at distance {d} with {r} rounds, using Stim's
            built-in circuit generator, with this noise: {_noise_words(p)}.
            The circuit must include detectors and one logical observable.""",
            reference=f"import stim\n\ndef solve():\n    return {_gen(name, d, r, p)}\n",
            check="circuit_matches", params={"expr": _gen(name, d, r, p), "distance": d, "shots": 200_000}))

    # ---- F2: build a circuit by hand
    T.append(Task(
        id="hand-1", family="handbuilt", level=3,
        prompt="""
        Without using stim.Circuit.generated, solve() must return a stim.Circuit for a 5-qubit phase-flip
        repetition code memory experiment that protects against Z errors. Use data qubits 0, 2, 4, 6, 8 and
        measure qubits 1, 3, 5, 7. Prepare the data qubits in |+>, run 4 rounds of X-type parity checks on
        neighbouring data qubits, and apply Z_ERROR(0.02) to every data qubit at the start of each round.
        Finish by measuring the data qubits in the X basis. Declare detectors for every parity check in every
        round, including a final layer built from the data measurements, and one logical observable.
        There is no other noise.""",
        reference=textwrap.dedent("""\
            import stim

            def solve():
                data, anc = [0, 2, 4, 6, 8], [1, 3, 5, 7]
                c = stim.Circuit()
                c.append("RX", data); c.append("R", anc)
                for r in range(4):
                    c.append("Z_ERROR", data, 0.02)
                    c.append("H", anc)
                    for a in anc: c.append("CX", [a, a - 1])
                    for a in anc: c.append("CX", [a, a + 1])
                    c.append("H", anc)
                    c.append("MR", anc)
                    for k in range(4):
                        t = [stim.target_rec(-4 + k)]
                        if r > 0: t.append(stim.target_rec(-8 + k))
                        c.append("DETECTOR", t, [2 * k + 1, r])
                c.append("MX", data)
                for k in range(4):
                    c.append("DETECTOR", [stim.target_rec(-5 + k), stim.target_rec(-4 + k), stim.target_rec(-9 + k)], [2 * k + 1, 4])
                c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], 0)
                return c
            """),
        check="handbuilt", params={"detectors": 20, "observables": 1, "distance": 5, "max_qubits": 9,
                                   "forbid": ["X_ERROR", "DEPOLARIZE1", "DEPOLARIZE2"], "require": ["Z_ERROR"],
                                   "ler_shots": 200_000}))
    T.append(Task(
        id="hand-2", family="handbuilt", level=3,
        prompt="""
        Without using stim.Circuit.generated, solve() must return a stim.Circuit for the [[4,2,2]] error
        detecting code on data qubits 0 to 3. Prepare the logical state stabilized by XXXX, ZZZZ, Z0*Z1 and
        Z0*Z2 (that is, logical |00>), apply DEPOLARIZE1(0.01) to all four data qubits, then measure the two
        stabilizers XXXX and ZZZZ once using stim's MPP instruction, then measure all data qubits in the Z basis.
        Declare one detector for each stabilizer measurement, one detector comparing the product of the final
        data measurements with the ZZZZ measurement, and two logical observables: Z0*Z1 and Z0*Z2 taken from
        the final data measurements.""",
        reference=textwrap.dedent("""\
            import stim

            def solve():
                return stim.Circuit('''
                    RX 0
                    R 1 2 3
                    CX 0 1 0 2 0 3
                    DEPOLARIZE1(0.01) 0 1 2 3
                    MPP X0*X1*X2*X3 Z0*Z1*Z2*Z3
                    DETECTOR rec[-2]
                    DETECTOR rec[-1]
                    M 0 1 2 3
                    DETECTOR rec[-1] rec[-2] rec[-3] rec[-4] rec[-5]
                    OBSERVABLE_INCLUDE(0) rec[-4] rec[-3]
                    OBSERVABLE_INCLUDE(1) rec[-4] rec[-2]
                ''')
            """),
        check="handbuilt", params={"detectors": 3, "observables": 2, "undetectable_weight": 2, "max_qubits": 4,
                                   "require": ["DEPOLARIZE1", "MPP"], "forbid": []}))
    T.append(Task(
        id="hand-3", family="handbuilt", level=2,
        prompt="""
        Without using stim.Circuit.generated, solve() must return a stim.Circuit that prepares a 6-qubit GHZ
        state on qubits 0 to 5 with a chain of CX gates, applies DEPOLARIZE2(0.01) after every CX on the two
        qubits it acted on, then measures the five parity checks Z0*Z1, Z1*Z2, Z2*Z3, Z3*Z4, Z4*Z5 with MPP
        and declares one detector per check. Declare one logical observable equal to the X0*X1*X2*X3*X4*X5
        parity, measured with MPP after the checks.""",
        reference=textwrap.dedent("""\
            import stim

            def solve():
                c = stim.Circuit("H 0")
                for i in range(5):
                    c.append("CX", [i, i + 1]); c.append("DEPOLARIZE2", [i, i + 1], 0.01)
                for i in range(5):
                    c.append("MPP", [stim.target_z(i), stim.target_combiner(), stim.target_z(i + 1)])
                    c.append("DETECTOR", [stim.target_rec(-1)])
                t = []
                for i in range(6):
                    t += [stim.target_x(i), stim.target_combiner()]
                c.append("MPP", t[:-1])
                c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], 0)
                return c
            """),
        check="handbuilt", params={"detectors": 5, "observables": 1, "max_qubits": 6,
                                   "require": ["DEPOLARIZE2", "MPP"], "forbid": [], "ler_shots": 200_000}))

    # ---- F3: analyse a given circuit, exact answers
    base = _gen("surface_code:rotated_memory_z", 5, 5, 2e-3)
    rep = _gen("repetition_code:memory", 9, 6, 3e-3)
    for tid, expr, ask, key, body in [
        ("ana-1", base, "the number of detectors and the number of logical observables, as a tuple (detectors, observables)",
         "tuple", "return (c.num_detectors, c.num_observables)"),
        ("ana-2", base, "the number of error mechanisms in its detector error model when built with decompose_errors=True",
         "int", "return c.detector_error_model(decompose_errors=True).num_errors"),
        ("ana-3", base, "the number of physical error mechanisms in a shortest graphlike undetectable logical error",
         "int", "return len(c.shortest_graphlike_error())"),
        ("ana-4", rep, "the number of error mechanisms in its detector error model (decompose_errors=True) that flip the logical observable",
         "int", "dem = c.detector_error_model(decompose_errors=True).flattened()\n    return sum(1 for i in dem if i.type == 'error' and any(t.is_logical_observable_id() for t in i.targets_copy()))"),
        ("ana-5", rep, "the number of qubits, the number of measurements and the number of TICK instructions in the fully flattened circuit, as a tuple (qubits, measurements, ticks)",
         "tuple", "return (c.num_qubits, c.num_measurements, c.num_ticks)"),
        ("ana-6", base, "the largest probability of any single error mechanism in its detector error model (decompose_errors=True), as a float",
         "float", "dem = c.detector_error_model(decompose_errors=True).flattened()\n    return max(i.args_copy()[0] for i in dem if i.type == 'error')"),
    ]:
        T.append(Task(id=tid, family="analyse", level=1 if key != "float" else 2,
                      prompt=f"Let c = {expr}.\nsolve() must return {ask}.",
                      reference=f"import stim\n\ndef solve():\n    c = {expr}\n    {body}\n",
                      check="exact", params={"kind": key}))

    # ---- F4: decode and estimate logical error rates
    for i, (expr, shots, corr) in enumerate([(_gen("surface_code:rotated_memory_z", 3, 3, 3e-3), 200_000, False),
                                             (_gen("surface_code:rotated_memory_x", 5, 5, 3e-3), 200_000, False),
                                             (_gen("repetition_code:memory", 9, 9, 1e-2), 400_000, False)]):
        T.append(Task(
            id=f"dec-{i + 1}", family="decode", level=2,
            prompt=f"""
            Let c = {expr}.
            Decode it with minimum-weight perfect matching (pymatching) built from the circuit's detector error
            model with decompose_errors=True. solve() must return the logical error rate per shot as a float,
            estimated from at least {shots} shots.""",
            reference=textwrap.dedent(f"""\
                import numpy as np, pymatching, stim

                def solve():
                    c = {expr}
                    det, obs = c.compile_detector_sampler(seed=7).sample({shots}, separate_observables=True)
                    m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
                    return float(np.any(m.decode_batch(det) != obs, axis=1).mean())
                """),
            check="rate", params={"shots": shots}))
    expr = _gen("surface_code:rotated_memory_z", 5, 15, 3e-3)
    T.append(Task(
        id="dec-4", family="decode", level=2,
        prompt=f"""
        Let c = {expr}.
        Decode with pymatching as usual. solve() must return the logical error rate per round, as a float,
        using the standard conversion 1 - 2*E_shot = (1 - 2*e_round)^rounds, from at least 200000 shots.""",
        reference=textwrap.dedent(f"""\
            import numpy as np, pymatching, stim

            def solve():
                c = {expr}
                det, obs = c.compile_detector_sampler(seed=7).sample(200000, separate_observables=True)
                m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
                e = float(np.any(m.decode_batch(det) != obs, axis=1).mean())
                return 0.5 * (1 - (1 - 2 * e) ** (1 / 15))
            """),
        check="rate", params={"shots": 200_000, "rel": 0.12}))
    expr = _gen("surface_code:rotated_memory_z", 5, 5, 4e-3)
    T.append(Task(
        id="dec-5", family="decode", level=3,
        prompt=f"""
        Let c = {expr}.
        solve() must return a tuple (plain, correlated) of logical error rates per shot from at least 300000
        shots each: plain is ordinary pymatching decoding, correlated is pymatching with its two-pass
        correlated matching enabled (enable_correlations=True when building the matcher and when decoding).""",
        reference=textwrap.dedent(f"""\
            import numpy as np, pymatching, stim

            def solve():
                c = {expr}
                det, obs = c.compile_detector_sampler(seed=7).sample(300000, separate_observables=True)
                dem = c.detector_error_model(decompose_errors=True)
                a = pymatching.Matching.from_detector_error_model(dem).decode_batch(det)
                m = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)
                b = m.decode_batch(det, enable_correlations=True)
                f = lambda x: float(np.any(x != obs, axis=1).mean())
                return (f(a), f(b))
            """),
        check="rate_pair", params={"shots": 300_000}))
    expr = _gen("surface_code:rotated_memory_z", 3, 3, 3e-3)
    T.append(Task(
        id="dec-6", family="decode", level=2,
        prompt=f"""
        Let c = {expr}.
        solve() must return the fraction of shots in which no detector fires, as a float, from at least
        200000 shots.""",
        reference=textwrap.dedent(f"""\
            import numpy as np, stim

            def solve():
                c = {expr}
                det = c.compile_detector_sampler(seed=7).sample(200000)
                return float((~det.any(axis=1)).mean())
            """),
        check="rate", params={"shots": 200_000, "rel": 0.03}))

    # ---- F5: scaling and thresholds
    e3, e5 = _gen("surface_code:rotated_memory_z", 3, 9, 2e-3), _gen("surface_code:rotated_memory_z", 5, 9, 2e-3)
    T.append(Task(
        id="scale-1", family="scaling", level=3,
        prompt=f"""
        Let c3 = {e3}
        and c5 = {e5}.
        Decode both with pymatching (decompose_errors=True). solve() must return the error suppression factor
        Lambda = (logical error rate of c3) / (logical error rate of c5) as a float, with at least 100000 shots
        for c3 and at least 1000000 shots for c5.""",
        reference=textwrap.dedent(f"""\
            import numpy as np, pymatching, stim

            def rate(c, n):
                det, obs = c.compile_detector_sampler(seed=7).sample(n, separate_observables=True)
                m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
                return float(np.any(m.decode_batch(det) != obs, axis=1).mean())

            def solve():
                return rate({e3}, 100000) / rate({e5}, 1000000)
            """),
        check="ratio", params={"rel": 0.15}))
    T.append(Task(
        id="scale-2", family="scaling", level=4,
        prompt="""
        Consider rotated surface code Z-basis memory experiments from stim.Circuit.generated with a uniform
        noise model: after_clifford_depolarization, before_round_data_depolarization,
        before_measure_flip_probability and after_reset_flip_probability all equal to p, and rounds equal to
        the distance. Decoding with pymatching (decompose_errors=True), estimate the threshold: the value of p
        at which the logical error rate per shot of distance 3 equals that of distance 7.
        solve() must return that p as a float.""",
        reference=textwrap.dedent("""\
            import numpy as np, pymatching, stim

            def rate(d, p, n=60000):
                c = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=d,
                    after_clifford_depolarization=p, before_round_data_depolarization=p,
                    before_measure_flip_probability=p, after_reset_flip_probability=p)
                det, obs = c.compile_detector_sampler(seed=7).sample(n, separate_observables=True)
                m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
                return float(np.any(m.decode_batch(det) != obs, axis=1).mean())

            def solve():
                ps = np.linspace(0.004, 0.011, 8)
                diff = np.array([np.log(rate(7, p)) - np.log(rate(3, p)) for p in ps])
                i = int(np.nonzero(np.diff(np.sign(diff)))[0][0])
                return float(ps[i] - diff[i] * (ps[i + 1] - ps[i]) / (diff[i + 1] - diff[i]))
            """),
        check="band", params={"abs": 0.0012}))
    T.append(Task(
        id="scale-3", family="scaling", level=3,
        prompt="""
        For distances 3, 5 and 7, let c_d = stim.Circuit.generated("repetition_code:memory", distance=d,
        rounds=10, before_round_data_depolarization=0.06, before_measure_flip_probability=0.03).
        Decode each with pymatching using at least 400000 shots. The logical error rate per shot falls roughly
        geometrically with distance. solve() must return the average factor by which it falls for each
        increase of the distance by 2, computed as sqrt(rate(3) / rate(7)), as a float.""",
        reference=textwrap.dedent("""\
            import numpy as np, pymatching, stim

            def rate(d, n=400000):
                c = stim.Circuit.generated("repetition_code:memory", distance=d, rounds=10,
                    before_round_data_depolarization=0.06, before_measure_flip_probability=0.03)
                det, obs = c.compile_detector_sampler(seed=7).sample(n, separate_observables=True)
                m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
                return float(np.any(m.decode_batch(det) != obs, axis=1).mean())

            def solve():
                return float(np.sqrt(rate(3) / rate(7)))
            """),
        check="ratio", params={"rel": 0.08}))

    # ---- F6: debug a broken circuit
    T.append(Task(
        id="fix-1", family="debug", level=3,
        prompt=f"""
        Stim refuses to build a detector error model for the following [[4,2,2]] code circuit because some
        detectors are not deterministic. Fix the detector declarations only: do not change any other
        instruction. Keep every detector that can be made valid. solve() must return the fixed stim.Circuit.

        {textwrap.indent(BROKEN_422, '        ').strip()}""",
        reference="import stim\n\ndef solve():\n    return stim.Circuit('''" + BROKEN_422.replace(
            "DETECTOR rec[-2]\nDETECTOR rec[-1]\nDEPOLARIZE1", "DETECTOR rec[-1]\nDEPOLARIZE1").replace(
            "DETECTOR rec[-2]\nDETECTOR rec[-1] rec[-3]", "DETECTOR rec[-2] rec[-4]\nDETECTOR rec[-1] rec[-3]") + "''')\n",
        check="fixed", params={"original": BROKEN_422, "detectors": 4, "undetectable_weight": 2}))
    T.append(Task(
        id="fix-2", family="debug", level=3,
        prompt=f"""
        The following Stim circuit is meant to be a distance-3 bit-flip repetition code memory experiment, but
        a single physical error can flip the logical observable without firing any detector. Add the missing
        detectors so that the shortest undetectable logical error has length 3. Do not change any other
        instruction. solve() must return the fixed stim.Circuit.

        {textwrap.indent(BROKEN_FINAL, '        ').strip()}""",
        reference="import stim\n\ndef solve():\n    return stim.Circuit('''" + BROKEN_FINAL.replace(
            "OBSERVABLE_INCLUDE", "DETECTOR(1, 1) rec[-3] rec[-2] rec[-5]\nDETECTOR(3, 1) rec[-2] rec[-1] rec[-4]\nOBSERVABLE_INCLUDE") + "''')\n",
        check="fixed", params={"original": BROKEN_FINAL, "detectors": 4, "distance": 3}))
    T.append(Task(
        id="fix-3", family="debug", level=2,
        prompt="""
        This code is meant to estimate a logical error rate but always reports about 50 percent:

            c = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=3,
                                       after_clifford_depolarization=0.002)
            det, obs = c.compile_detector_sampler().sample(100000, separate_observables=True)
            dem = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3,
                                         after_clifford_depolarization=0.002).detector_error_model(decompose_errors=True)
            m = pymatching.Matching.from_detector_error_model(dem)
            rate = np.any(m.decode_batch(det) != obs, axis=1).mean()

        Find the bug. solve() must return the correct logical error rate per shot for the X-basis circuit as a
        float, from at least 400000 shots.""",
        reference=textwrap.dedent("""\
            import numpy as np, pymatching, stim

            def solve():
                c = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=3,
                                           after_clifford_depolarization=0.002)
                det, obs = c.compile_detector_sampler(seed=7).sample(400000, separate_observables=True)
                m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
                return float(np.any(m.decode_batch(det) != obs, axis=1).mean())
            """),
        check="rate", params={"shots": 400_000, "rel": 0.15}))

    # ---- F7: sinter
    T.append(Task(
        id="sinter-1", family="sinter", level=3,
        prompt=f"""
        Use sinter.collect with the pymatching decoder to estimate logical error rates of rotated surface code
        Z-basis memory experiments at distances 3 and 5 with rounds equal to the distance, for p in
        (0.002, 0.004), with noise per p as: {_noise_words(0.002).replace('0.002', 'p').replace('0.0002', 'p/10').replace('0.01', '5p').replace('0.004', '2p')}.
        Collect at least 100000 shots per point. solve() must return a dict mapping (distance, p) to
        (shots, errors).""",
        reference=textwrap.dedent("""\
            import sinter, stim

            def solve():
                tasks = [sinter.Task(circuit=stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=d,
                            after_clifford_depolarization=p, before_round_data_depolarization=p / 10,
                            before_measure_flip_probability=5 * p, after_reset_flip_probability=2 * p),
                         json_metadata={"d": d, "p": p}) for d in (3, 5) for p in (0.002, 0.004)]
                stats = sinter.collect(num_workers=4, tasks=tasks, decoders=["pymatching"], max_shots=100000)
                return {(s.json_metadata["d"], s.json_metadata["p"]): (s.shots, s.errors) for s in stats}
            """),
        check="sinter_table", params={"min_shots": 100_000}))

    # ---- F8: detector error models and matching graphs
    T.append(Task(
        id="dem-1", family="dem", level=2,
        prompt=f"""
        Build a pymatching.Matching from this detector error model:

        {textwrap.indent(DEM_SMALL, '        ').strip()}

        solve() must return a list with the predicted value (0 or 1) of logical observable L0 for each of these
        four syndromes, given as lists of the detectors that fired: [0], [0, 1], [1, 3], [2].""",
        reference=textwrap.dedent(f"""\
            import numpy as np, pymatching, stim

            def solve():
                m = pymatching.Matching.from_detector_error_model(stim.DetectorErrorModel({DEM_SMALL!r}))
                out = []
                for fired in ([0], [0, 1], [1, 3], [2]):
                    s = np.zeros(4, dtype=np.uint8); s[fired] = 1
                    out.append(int(m.decode(s)[0]))
                return out
            """),
        check="exact", params={"kind": "list"}))
    T.append(Task(
        id="dem-2", family="dem", level=2,
        prompt=f"""
        Build a pymatching.Matching from this detector error model:

        {textwrap.indent(DEM_SMALL, '        ').strip()}

        solve() must return the total weight of the minimum-weight matching for the syndrome in which
        detectors 1 and 3 fire, as a float (use pymatching's own edge weights, log((1-p)/p)).""",
        reference=textwrap.dedent(f"""\
            import numpy as np, pymatching, stim

            def solve():
                m = pymatching.Matching.from_detector_error_model(stim.DetectorErrorModel({DEM_SMALL!r}))
                s = np.zeros(4, dtype=np.uint8); s[[1, 3]] = 1
                return float(m.decode(s, return_weight=True)[1])
            """),
        check="exact", params={"kind": "float"}))
    expr = _gen("surface_code:rotated_memory_z", 3, 2, 1e-3)
    T.append(Task(
        id="dem-3", family="dem", level=2,
        prompt=f"""
        Let c = {expr}.
        solve() must return a tuple (edges, boundary_edges): the number of edges in the pymatching graph built
        from its detector error model (decompose_errors=True) that connect two detectors, and the number that
        connect a detector to the boundary.""",
        reference=textwrap.dedent(f"""\
            import pymatching, stim

            def solve():
                c = {expr}
                m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
                e = m.edges()
                return (sum(1 for a, b, _ in e if b is not None), sum(1 for a, b, _ in e if b is None))
            """),
        check="exact", params={"kind": "tuple"}))
    return T
