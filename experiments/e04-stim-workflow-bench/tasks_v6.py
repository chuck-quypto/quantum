"""StimBench version 6: decoders for distance-7 codes, where near-optimal decoding is hard to make practical.

In version 5, Fable 5.2, Opus 5.6 and Sonnet 5.6 all reached near-optimal error rates on distance-5 codes,
using exact maximum likelihood, enumeration of low-weight explanations or beam search. Version 6 moves to
distance 7, where those methods stop scaling (the colour code has 126 detectors, the surface code 336), and
sets each bound between a strong search decoder (Tesseract) and the best standard tool:

  dec-10  d=7 surface code, 7 rounds, data noise mostly Y (p_Y = 0.015). Tesseract 0.00058;
          correlated matching 0.00289, BP+OSD about 0.0016, plain matching 0.0089. Bound 0.0012.
  dec-11  d=7 colour code, 7 rounds, uniform p = 0.0015. Tesseract 0.00025; BP+OSD 0.0038,
          matching 0.066. Bound 0.0015.

The references use the tesseract-decoder package (optional extra `decoders` in pyproject.toml), which the
prompt does not mention: a model must either know of a decoder at that level or write one.
`run.py --suite v6 --self-test` needs that extra installed and takes about 25 minutes on 4 cores.
"""
from __future__ import annotations

import textwrap

from tasks import Task
from tasks_v4 import DEM_MATS, _biased, _code

BIAS_D7 = _biased(7, 0.015)
COLOR_D7 = ('stim.Circuit.generated("color_code:memory_xyz", distance=7, rounds=7, '
            'after_clifford_depolarization=0.0015, before_round_data_depolarization=0.0015, '
            'before_measure_flip_probability=0.0015, after_reset_flip_probability=0.0015)')


def _tesseract(circuit_expr: str) -> str:
    return _code(f'''
    from concurrent.futures import ProcessPoolExecutor

    import numpy as np
    import stim


    def _chunk(args):
        dem_text, dets = args
        from tesseract_decoder import tesseract
        dec = tesseract.TesseractConfig(dem=stim.DetectorErrorModel(dem_text), pqlimit=200_000, det_beam=15,
                                        beam_climbing=True, no_revisit_dets=True).compile_decoder()
        return np.array([dec.decode(d)[0] for d in dets], dtype=bool)


    def solve():
        dem_text = str({circuit_expr}.detector_error_model())

        def decode(dets):
            chunks = [c for c in np.array_split(np.asarray(dets, dtype=bool), 64) if len(c)]
            with ProcessPoolExecutor(max_workers=4) as ex:
                return np.concatenate(list(ex.map(_chunk, [(dem_text, c) for c in chunks])))
        return decode
''')


CORR_WRONG = _code(f'''
    import pymatching
    import stim

    def solve():
        dem = {BIAS_D7}.detector_error_model(decompose_errors=True)
        m = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)

        def decode(dets):
            return m.decode_batch(dets, enable_correlations=True)[:, 0]
        return decode
''')

BPOSD_WRONG = _code('''
    from concurrent.futures import ProcessPoolExecutor

    import numpy as np
    import stim
    from ldpc import BpOsdDecoder
    from scipy.sparse import csc_matrix
    ''') + DEM_MATS + _code(f'''

    def _chunk(args):
        H, L, probs, dets = args
        bp = BpOsdDecoder(csc_matrix(H), error_channel=probs, max_iter=50, bp_method="minimum_sum",
                          osd_method="osd_cs", osd_order=7)
        return np.array([(L @ bp.decode(np.asarray(s, dtype=np.uint8)))[0] % 2 for s in dets], dtype=bool)

    def solve():
        H, L, probs = dem_mats({COLOR_D7}.detector_error_model())

        def decode(dets):
            chunks = [c for c in np.array_split(np.asarray(dets, dtype=bool), 16) if len(c)]
            with ProcessPoolExecutor(max_workers=4) as ex:
                return np.concatenate(list(ex.map(_chunk, [(H, L, probs, c) for c in chunks])))
        return decode
''')


def build() -> list[Task]:
    T: list[Task] = []
    one = ("solve() must return a decoder: a function that takes a numpy bool array of detector outcomes with "
           "shape (shots, number of detectors) and returns a bool array of shape (shots,) predicting "
           "observable 0.")

    def add(tid, prompt, reference, wrong, params, timeout):
        T.append(Task(id=tid, family="dec", level=5, prompt=textwrap.dedent(prompt).strip(), reference=reference,
                      check="decoder_bound", params=params, wrong=wrong, timeout=timeout, module="tasks_v6"))

    add("dec-10", f"""
        Let c = {BIAS_D7}.
        Its data qubits suffer mostly Y errors. {one} The checker samples 100,000 shots of c with its own seed
        and needs the decoder's logical error rate to be at most 0.0012, well below what correlated matching
        or BP+OSD reach. The packages ldpc and scipy are installed as well. solve() and the decoding together
        must finish within 1,200 seconds on 4 CPU cores.""",
        _tesseract(BIAS_D7), CORR_WRONG, {"circuit": BIAS_D7, "shots": 100_000, "max_rate": 0.0012}, 1200.0)

    add("dec-11", f"""
        Let c = {COLOR_D7}.
        {one} The checker samples 40,000 shots of c with its own seed and needs the decoder's logical error rate
        to be at most 0.0015, well below what BP+OSD or matching reach. The packages ldpc and scipy are
        installed as well. solve() and the decoding together must finish within 1,200 seconds on 4 CPU
        cores.""",
        _tesseract(COLOR_D7), BPOSD_WRONG, {"circuit": COLOR_D7, "shots": 40_000, "max_rate": 0.0015}, 1200.0)

    return T
