import stim


def solve():
    supports = [[0, 1, 2, 3], [1, 2, 4, 5], [2, 3, 5, 6]]
    c = stim.Circuit()
    c.append("R", list(range(14)))
    count = 0  # number of measurements so far

    def det(idxs):
        c.append("DETECTOR", [stim.target_rec(i - count) for i in idxs])

    def base(r):
        return 12 * r

    # offsets within a round
    ZA, XA, ZB, XB = 0, 3, 6, 9

    for r in range(3):
        if r >= 1:
            c.append("CX", [t for i in range(7) for t in (i, 7 + i)])
            c.append("DEPOLARIZE2", [t for i in range(7) for t in (i, 7 + i)], 0.01)
        c.append("DEPOLARIZE1", list(range(14)), 0.01)
        for off, pauli, blk in [(ZA, "Z", 0), (XA, "X", 0), (ZB, "Z", 1), (XB, "X", 1)]:
            for s in supports:
                targets = []
                for j, q in enumerate(s):
                    if j:
                        targets.append(stim.target_combiner())
                    t = stim.target_z(q + 7 * blk) if pauli == "Z" else stim.target_x(q + 7 * blk)
                    targets.append(t)
                c.append("MPP", targets, 0.005)
                count += 1
        b = base(r)
        p = base(r - 1) if r >= 1 else None
        for k in range(3):
            if r == 0:
                det([b + ZA + k])
                det([b + ZB + k])
            else:
                det([b + ZA + k, p + ZA + k])
                det([b + ZB + k, p + ZA + k, p + ZB + k])
                det([b + XA + k, p + XA + k, p + XB + k])
                det([b + XB + k, p + XB + k])

    c.append("M", list(range(14)))
    first = count
    count += 14
    last = base(2)
    for blk, off in [(0, ZA), (1, ZB)]:
        for k, s in enumerate(supports):
            det([first + 7 * blk + q for q in s] + [last + off + k])
    c.append("OBSERVABLE_INCLUDE", [stim.target_rec(first + q - count) for q in range(7)], 0)
    c.append("OBSERVABLE_INCLUDE", [stim.target_rec(first + 7 + q - count) for q in range(7)], 1)
    return c
