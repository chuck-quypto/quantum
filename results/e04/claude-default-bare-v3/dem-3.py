import math


def solve():
    # Detector chain: a_0, b_0, a_1, b_1, ..., a_N  (N blocks)
    # Per block k:
    #   e1 (p1): a_k
    #   e2 (p2): a_k, b_k
    #   e3 (p3): b_k, a_{k+1}
    #   e4 (p4): b_k            (L0 does not affect detectors)
    # State s = parity carried into a_k from the previous block's e3.
    # Constraints: s ^ e1 ^ e2 = 0, e2 ^ e3 ^ e4 = 0, next state s' = e3.
    p1, p2, p3, p4 = 0.01, 0.02, 0.005, 0.003
    N = 1000000

    def pr(p, bit):
        return p if bit else 1.0 - p

    T = [[0.0, 0.0], [0.0, 0.0]]
    for s in (0, 1):
        for sp in (0, 1):
            tot = 0.0
            for e2 in (0, 1):
                e1 = s ^ e2
                e4 = sp ^ e2
                tot += pr(p2, e2) * pr(p1, e1) * pr(p4, e4)
            T[s][sp] = pr(p3, sp) * tot

    def mul(A, la, B, lb):
        C = [
            [
                A[0][0] * B[0][0] + A[0][1] * B[1][0],
                A[0][0] * B[0][1] + A[0][1] * B[1][1],
            ],
            [
                A[1][0] * B[0][0] + A[1][1] * B[1][0],
                A[1][0] * B[0][1] + A[1][1] * B[1][1],
            ],
        ]
        n = max(C[0][0], C[0][1], C[1][0], C[1][1])
        C = [[C[0][0] / n, C[0][1] / n], [C[1][0] / n, C[1][1] / n]]
        return C, la + lb + math.log(n)

    R, lr = [[1.0, 0.0], [0.0, 1.0]], 0.0
    M, lm = T, 0.0
    n = N
    while n:
        if n & 1:
            R, lr = mul(R, lr, M, lm)
        n >>= 1
        if n:
            M, lm = mul(M, lm, M, lm)

    # Start with incoming parity 0 at a_0, and the final detector a_N needs parity 0.
    return float(math.log(R[0][0]) + lr)


if __name__ == "__main__":
    print(solve())
