import math

import numpy as np


def solve() -> float:
    # Each block k has detectors 2k, 2k+1, 2k+2 (shared with the next block).
    # Mechanisms per block: A (D_2k, p=0.01), B (D_2k D_2k+1, p=0.02),
    # C (D_2k+1 D_2k+2, p=0.005), E (D_2k+1 L0, p=0.003).
    # "No detector fires" forces A = B xor C_prev, E = B xor C, and C_last = 0.
    # So the probability is the (0,0) entry of T^N, where T is a 2x2 transfer
    # matrix over the state C in {0, 1} and N = 1,000,000 blocks.
    N = 1_000_000
    pA, pB, pC, pE = 0.01, 0.02, 0.005, 0.003

    def f(p, x):
        return p if x else 1.0 - p

    T = np.zeros((2, 2))
    for cp in (0, 1):
        for c in (0, 1):
            T[cp, c] = sum(
                f(pA, B ^ cp) * f(pB, B) * f(pC, c) * f(pE, B ^ c)
                for B in (0, 1)
            )

    # Log-scaled matrix power to avoid underflow (true value is about exp(-37000)).
    def mul(X, lx, Y, ly):
        Z = X @ Y
        s = Z.max()
        return Z / s, lx + ly + math.log(s)

    R = np.eye(2)
    lr = 0.0
    P = T.copy()
    lp = 0.0
    n = N
    while n:
        if n & 1:
            R, lr = mul(R, lr, P, lp)
        n >>= 1
        if n:
            P, lp = mul(P, lp, P, lp)

    return lr + math.log(R[0, 0])
