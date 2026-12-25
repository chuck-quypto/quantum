"""Frozen inputs for StimBench version 4 (run once; outputs are committed).

dec-8: a d=5, 3-round repetition code whose real noise differs from its annotation. The task gets the
annotated circuit (uniform p = 0.01) and 200,000 shots sampled from the real one, in which data qubit 4
also has an extra X_ERROR(0.2) every round and ancilla 3 an extra X_ERROR(0.2) before each measurement.
"""
from pathlib import Path

import stim

HERE = Path(__file__).resolve().parent
P, HOT_Q, HOT_A, P_HOT = 0.01, 4, 3, 0.2


def annotated() -> stim.Circuit:
    return stim.Circuit.generated("repetition_code:memory", distance=5, rounds=3, after_clifford_depolarization=P,
                                  before_round_data_depolarization=P, before_measure_flip_probability=P)


def real() -> stim.Circuit:
    out = stim.Circuit()
    for inst in annotated().flattened():
        if inst.name == "DEPOLARIZE1":
            out.append(inst)
            out.append("X_ERROR", [HOT_Q], P_HOT)
        elif inst.name in ("M", "MR"):
            out.append("X_ERROR", [HOT_A], P_HOT)
            out.append(inst)
        else:
            out.append(inst)
    return out


if __name__ == "__main__":
    (HERE / "drift_annotated.stim").write_text(str(annotated()) + "\n")
    (HERE / "drift_real.stim").write_text(str(real()) + "\n")
    det, obs = real().compile_detector_sampler(seed=20261225).sample(200_000, separate_observables=True)
    import numpy as np
    stim.write_shot_data_file(data=np.concatenate([det, obs], axis=1), path=str(HERE / "drift_train.b8"),
                              format="b8", num_detectors=det.shape[1], num_observables=obs.shape[1])
    print("wrote", det.shape)
