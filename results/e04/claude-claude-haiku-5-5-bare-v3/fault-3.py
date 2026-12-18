import stim
import numpy as np

# CIRCUIT: the string constant defined at the top of this file, unchanged.


def _rref_nullspace(M):
    """Return a GF(2) basis of {c : M @ c == 0 (mod 2)} as 0/1 numpy vectors."""
    M = (M % 2).astype(np.uint8)
    rows, cols = M.shape
    pivots = []
    r = 0
    for c in range(cols):
        if r == rows:
            break
        nz = np.flatnonzero(M[r:, c])
        if nz.size == 0:
            continue
        p = r + nz[0]
        if p != r:
            M[[r, p]] = M[[p, r]]
        mask = M[:, c].astype(bool)
        mask[r] = False
        M[mask] ^= M[r]
        pivots.append(c)
        r += 1
    R = M[:r]
    free = [c for c in range(cols) if c not in set(pivots)]
    basis = []
    for f in free:
        v = np.zeros(cols, dtype=np.uint8)
        v[f] = 1
        for j, p in enumerate(pivots):
            v[p] = R[j, f]
        basis.append(v)
    return basis


def _to_int(vec):
    return sum(1 << int(i) for i in np.flatnonzero(vec))


def _insert(basis, v):
    """Insert v into an xor basis keyed by leading bit. Return True if independent."""
    while v:
        hb = v.bit_length() - 1
        if hb in basis:
            v ^= basis[hb]
        else:
            basis[hb] = v
            return True
    return False


def solve() -> stim.Circuit:
    circuit = stim.Circuit(CIRCUIT)
    n = circuit.num_measurements

    # Observable as a bitmask over measurement indices.
    obs_bits = 0
    for inst in circuit:
        if inst.name == "OBSERVABLE_INCLUDE":
            for t in inst.targets_copy():
                obs_bits ^= 1 << (n + t.value)

    # Noiseless sampling: nondeterministic outcomes are random, deterministic
    # ones are constant. Parities that are zero in every shot are exactly the
    # deterministic parities of the circuit.
    noiseless = circuit.without_noise()
    samples = noiseless.compile_sampler().sample(shots=2000).astype(np.uint8)
    null_vecs = _rref_nullspace(samples)

    # Build a basis of the deterministic space that starts with the observable,
    # so the observable is never a detector and detectors stay independent.
    basis = {}
    _insert(basis, obs_bits)
    detectors = []
    for v in null_vecs:
        x = _to_int(v)
        if _insert(basis, x):
            detectors.append(x)

    out = circuit.copy()
    for x in detectors:
        targets = []
        i = 0
        while x:
            if x & 1:
                targets.append(stim.target_rec(i - n))
            x >>= 1
            i += 1
        out.append("DETECTOR", targets)
    return out
