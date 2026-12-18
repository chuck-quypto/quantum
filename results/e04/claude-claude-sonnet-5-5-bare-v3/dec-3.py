import math
import numpy as np
import stim
import pymatching


def _build_circuit():
    return stim.Circuit.generated(
        "color_code:memory_xyz",
        distance=5,
        rounds=2,
        after_clifford_depolarization=0.003,
        before_round_data_depolarization=0.003,
        before_measure_flip_probability=0.003,
        after_reset_flip_probability=0.003,
    )


def _build_matching(c):
    dem = c.detector_error_model(
        decompose_errors=True, ignore_decomposition_failures=True
    ).flattened()
    m = pymatching.Matching()
    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        if p <= 0 or p >= 1:
            continue
        comps = [([], [])]
        for t in inst.targets_copy():
            if t.is_separator():
                comps.append(([], []))
            elif t.is_relative_detector_id():
                comps[-1][0].append(t.val)
            elif t.is_logical_observable_id():
                comps[-1][1].append(t.val)
        for dets, obs in comps:
            if not dets and not obs:
                continue
            # Split undecomposed hyperedges into pairs / boundary edges.
            chunks = []
            i = 0
            while i < len(dets):
                chunks.append(dets[i:i + 2])
                i += 2
            if not chunks:
                continue
            for k, ch in enumerate(chunks):
                fids = set(obs) if k == 0 else set()
                if len(ch) == 2:
                    m.add_edge(ch[0], ch[1], fault_ids=fids,
                               error_probability=p,
                               merge_strategy="independent")
                else:
                    m.add_boundary_edge(ch[0], fault_ids=fids,
                                        error_probability=p,
                                        merge_strategy="independent")
    return m


def solve():
    c = _build_circuit()
    m = _build_matching(c)

    def decoder(dets):
        dets = np.asarray(dets, dtype=np.uint8)
        pred = m.decode_batch(dets)
        pred = np.asarray(pred)
        if pred.ndim == 2:
            pred = pred[:, 0]
        return pred.astype(bool)

    return decoder
