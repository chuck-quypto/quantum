import numpy as np
import stim


def _wht_inplace(x):
    """In-place unnormalized Walsh-Hadamard transform of a length-2^n array."""
    n = x.size
    h = 1
    while h < n:
        a = x.reshape(-1, 2, h)
        u = a[:, 0, :]
        v = a[:, 1, :]
        t = u - v
        u += v
        v[...] = t
        h *= 2
    return x


def _build_circuit():
    return stim.Circuit(
        str(
            stim.Circuit.generated(
                "surface_code:rotated_memory_x",
                distance=3,
                rounds=3,
                after_clifford_depolarization=0.001,
                before_round_data_depolarization=0.01,
                before_measure_flip_probability=0.002,
            )
        ).replace("DEPOLARIZE1(0.01)", "PAULI_CHANNEL_1(0.00025, 0.01, 0.00025)")
    )


def solve():
    c = _build_circuit()
    nd = c.num_detectors  # 24
    dem = c.detector_error_model(approximate_disjoint_errors=True)

    # Exact maximum-likelihood decoding over the full syndrome space.
    # For independent error mechanisms e with probability p_e, the Fourier
    # transform of the joint (syndrome, observable) distribution is
    #   F[k] = prod_e (1 - 2 p_e)^{parity(<k, e>)}.
    # P[s, obs=0] - P[s, obs=1] is proportional to WHT_k( F[k, k_obs=1] )[s],
    # and log F[k, 1] = C - 0.5 * WHT(h)[k], where
    #   h[e_det] += log(1 - 2 p_e) * (-1)^{e_obs}.
    h = np.zeros(1 << nd, dtype=np.float64)
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        idx = 0
        obs = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                idx ^= 1 << t.val
            elif t.is_logical_observable_id():
                if t.val == 0:
                    obs ^= 1
        ce = np.log(1.0 - 2.0 * p)
        h[idx] += -ce if obs else ce

    _wht_inplace(h)
    h *= -0.5
    np.exp(h, out=h)
    _wht_inplace(h)
    table = h < 0  # True where observable flip is more likely
    del h

    weights = (1 << np.arange(nd)).astype(np.int64)

    def decoder(dets):
        dets = np.asarray(dets)
        if dets.ndim == 1:
            dets = dets.reshape(1, -1)
        idx = dets.astype(np.int64) @ weights
        return table[idx].astype(bool)

    return decoder


if __name__ == "__main__":
    import time

    t0 = time.time()
    dec = solve()
    c = _build_circuit()
    dets, obs = c.compile_detector_sampler(seed=12345).sample(
        300000, separate_observables=True
    )
    pred = dec(dets)
    print("logical error rate:", np.mean(pred != obs[:, 0]))
    print("time:", time.time() - t0)
