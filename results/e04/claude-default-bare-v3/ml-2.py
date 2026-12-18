import numpy as np
import stim
from concurrent.futures import ThreadPoolExecutor


def _circuit(p):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=3,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def _mechanisms(dem, pos, nd):
    """List of (mask, p) with bits remapped through pos (observable 0 -> pos[nd])."""
    out = []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        m = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                m ^= 1 << pos[t.val]
            elif t.is_logical_observable_id():
                m ^= 1 << pos[nd + t.val]
        out.append((m, p))
    return out


def _bit_order(dem, nd):
    """Greedy bit placement: detectors touched by few mechanisms go on top,
    so that few mechanisms need a full-size pass. Observable is bit 0."""
    ident = list(range(nd + 1))
    remaining = [m for m, _ in _mechanisms(dem, ident, nd)]
    unassigned = set(range(nd))
    pos = [0] * (nd + 1)
    for position in range(nd, 0, -1):
        best = None
        best_cnt = None
        for d in sorted(unassigned):
            cnt = sum(1 for m in remaining if (m >> d) & 1)
            if best_cnt is None or cnt < best_cnt:
                best, best_cnt = d, cnt
        pos[best] = position
        unassigned.remove(best)
        remaining = [m for m in remaining if not (m >> best) & 1]
    pos[nd] = 0
    return pos


def _xperm_copy(a, ml):
    """Return a copy of a with indices XORed by ml."""
    if ml == 0:
        return a.copy()
    b = (ml & -ml).bit_length() - 1
    rows = a.reshape(-1, 1 << b)
    idx = np.arange(rows.shape[0], dtype=np.intp) ^ (ml >> b)
    return np.take(rows, idx, axis=0).reshape(-1)


def _distribution(dem, pos, nd):
    """Exact joint distribution over (detectors, observable), all-positive arithmetic."""
    n = nd + 1
    mechs = [(m, p) for m, p in _mechanisms(dem, pos, nd) if m != 0]
    mechs.sort(key=lambda mp: mp[0].bit_length())
    P = np.zeros(1 << n, dtype=np.float64)
    P[0] = 1.0
    for m, p in mechs:
        k = m.bit_length() - 1
        h = 1 << k
        ml = m ^ h
        lo = P[:h]
        hi = P[h:2 * h]
        glo = _xperm_copy(lo, ml)
        ghi = _xperm_copy(hi, ml)
        glo *= p
        ghi *= p
        lo *= (1.0 - p)
        lo += ghi
        hi *= (1.0 - p)
        hi += glo
        del glo, ghi
    return P


def solve():
    dem_a = _circuit(0.002).detector_error_model()
    dem_t = _circuit(0.004).detector_error_model()
    nd = dem_a.num_detectors
    pos = _bit_order(dem_a, nd)

    with ThreadPoolExecutor(max_workers=2) as ex:
        fa = ex.submit(_distribution, dem_a, pos, nd)
        ft = ex.submit(_distribution, dem_t, pos, nd)
        Pa = fa.result()
        Pt = ft.result()

    # Observable is bit 0: even index = observable 0, odd index = observable 1.
    a0 = Pa[0::2]
    a1 = Pa[1::2]
    t0 = Pt[0::2]
    t1 = Pt[1::2]
    guess1 = a1 > a0  # guess 0 on exact tie
    wrong = np.where(guess1, t0, t1)
    return float(np.sum(wrong))


if __name__ == "__main__":
    print(solve())
