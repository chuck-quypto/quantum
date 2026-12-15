import itertools
import math


def solve():
    # Single-qubit Paulis: 0=I, 1=X, 2=Y, 3=Z
    idx = {'I': 0, 'X': 1, 'Y': 2, 'Z': 3}
    probs = [1.0 - 0.02 - 0.01 - 0.05, 0.02, 0.01, 0.05]

    stabs = [[idx[c] for c in s] for s in ("XZZXI", "IXZZX", "XIXZZ", "ZXIXZ")]
    logicals = [[idx[c] for c in s] for s in ("XXXXX", "ZZZZZ")]

    def anticommute(a, b):
        # Two Pauli strings anticommute iff they differ on an odd number
        # of positions where both are non-identity.
        n = 0
        for p, q in zip(a, b):
            if p != 0 and q != 0 and p != q:
                n ^= 1
        return n

    def syndrome(e):
        return tuple(anticommute(e, s) for s in stabs)

    def mul(a, b):
        # Product up to phase: I=00, X=10, Y=11, Z=01 in (x, z) bits
        to_xz = [(0, 0), (1, 0), (1, 1), (0, 1)]
        from_xz = {(0, 0): 0, (1, 0): 1, (1, 1): 2, (0, 1): 3}
        return [
            from_xz[(to_xz[p][0] ^ to_xz[q][0], to_xz[p][1] ^ to_xz[q][1])]
            for p, q in zip(a, b)
        ]

    all_paulis = list(itertools.product(range(4), repeat=5))

    # Minimum-weight correction for each syndrome
    best = {}
    for e in sorted(all_paulis, key=lambda e: sum(1 for p in e if p != 0)):
        s = syndrome(e)
        if s not in best:
            best[s] = e

    terms = []
    for e in all_paulis:
        corr = best[syndrome(e)]
        residual = mul(e, corr)
        # Residual commutes with all stabilizers; it is a nontrivial logical
        # iff it anticommutes with logical X or logical Z.
        if anticommute(residual, logicals[0]) or anticommute(residual, logicals[1]):
            pr = 1.0
            for p in e:
                pr *= probs[p]
            terms.append(pr)

    return float(math.fsum(terms))


if __name__ == "__main__":
    print(solve())
