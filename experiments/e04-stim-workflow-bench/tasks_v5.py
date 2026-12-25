"""StimBench version 5: three version 4 decoder tasks with bounds near the best decoders seen.

With a prompt that says no tools are available, Fable 5.2, Opus 5.6 and Sonnet 5.6 passed every version 4
task (December 2026), and several of their decoders beat our references by a wide margin. So version 4
separates them only from Haiku. Version 5 keeps the same settings and sets each bound between the best
decoder seen and the next best, with more shots so both sit at least about 5 standard errors from it:

  dec-6t  two Steane blocks, both observables. Best: exact state-tracking maximum likelihood (Opus 5.6),
          0.0140 on 300,000 shots. Next: maximum likelihood on the Z detectors only (Fable 5.2), 0.0161.
  dec-7t  d=5 colour code, 5 rounds. Best: enumeration of all one- and two-mechanism explanations
          (Opus 5.6), 0.0030 on 100,000 shots. Next: Fable 5.2's decoder, 0.0054.
  dec-9t  d=5 surface code with mostly Y noise. Best: beam-search maximum likelihood (Sonnet 5.6), 0.00035
          on 300,000 shots. Next: Opus 5.6's first decoder, 0.00093; correlated matching gets 0.0010.

The dec-8 setting (noise learned from data) was not tightened: on a million shots the best decoders reach
0.00254, our fitted matching 0.00262 and the weakest passing one 0.00293, too close for a fair bound.
References and plausible wrong solutions are the models' own answers from version 4, frozen in v5_data/.
`run.py --suite v5 --self-test` checks that each reference passes and each wrong solution fails.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

from tasks import Task
from tasks_v4 import BIAS_D5, COLOR_D5R5, _steane2_circuit

DATA = Path(__file__).resolve().parent / "v5_data"


def _read(name: str) -> str:
    return (DATA / name).read_text()


def build() -> list[Task]:
    T: list[Task] = []
    steane2 = str(_steane2_circuit())

    def add(tid, prompt, reference, wrong, params, *, timeout, consts=None, data=None):
        text = textwrap.dedent(prompt).strip()
        if data:
            text += "\n\n" + data.rstrip("\n")
        T.append(Task(id=tid, family="dec", level=5, prompt=text, reference=reference, check="decoder_bound",
                      params=params, wrong=wrong, timeout=timeout, consts=consts or {}, module="tasks_v5"))

    one = ("solve() must return a decoder: a function that takes a numpy bool array of detector outcomes with "
           "shape (shots, number of detectors) and returns a bool array of shape (shots,) predicting "
           "observable 0.")

    add("dec-6t", """
        The circuit below, given to you as the string constant CIRCUIT (already defined at the top of
        solution.py), holds two Steane [[7,1,3]] blocks joined by transversal CNOTs between rounds, and has two
        observables. solve() must return a decoder: a function that takes a numpy bool array of detector
        outcomes with shape (shots, number of detectors) and returns a bool array of shape (shots, 2)
        predicting both observables. A shot fails if either prediction is wrong. The checker samples 300,000
        shots with its own seed and needs a failure rate of at most 0.0150, which is close to optimal. The
        packages ldpc and scipy are installed as well. solve() and the decoding together must finish within
        300 seconds.""",
        _read("ref_dec6_opus56.py"), _read("wrong_dec6_fable52.py"),
        {"circuit": f"stim.Circuit({steane2!r})", "shots": 300_000, "max_rate": 0.0150, "observables": 2},
        timeout=300.0, consts={"CIRCUIT": steane2}, data=steane2)

    add("dec-7t", f"""
        Let c = {COLOR_D5R5}.
        {one} The checker samples 100,000 shots of c with its own seed and needs the decoder's logical error
        rate to be at most 0.0042, which is well below what BP+OSD or matching reach. The packages ldpc and
        scipy are installed as well. solve() and the decoding together must finish within 900 seconds on 4
        CPU cores.""",
        _read("ref_dec7_opus56.py"), _read("wrong_dec7_fable52.py"),
        {"circuit": COLOR_D5R5, "shots": 100_000, "max_rate": 0.0042}, timeout=900.0)

    add("dec-9t", f"""
        Let c = {BIAS_D5}.
        Its data qubits suffer mostly Y errors. {one} The checker samples 300,000 shots of c with its own seed
        and needs the decoder's logical error rate to be at most 0.0006, which is well below what correlated
        matching reaches. solve() and the decoding together must finish within 600 seconds on 4 CPU cores.""",
        _read("ref_dec9_sonnet56.py"), _read("wrong_dec9_opus56.py"),
        {"circuit": BIAS_D5, "shots": 300_000, "max_rate": 0.0006}, timeout=600.0)

    return T
