from qwb.referees.reversible import ReversibleCircuit


def _c_add_and_finish(
    c: ReversibleCircuit,
    ctrl: int,
    prev_a: int,
    x: list[int],
    y: list[int],
    s_lo: int,
    s_hi: int,
    zeros: list[int],
) -> None:
    k = len(x)
    g = min(k - 1, len(zeros))
    t = zeros[:g]

    c.and_compute(x[0], y[0], t[0])
    for i in range(1, g):
        c.cx(t[i - 1], x[i])
        c.cx(t[i - 1], y[i])
        c.and_compute(x[i], y[i], t[i])
        c.cx(t[i - 1], t[i])

    for i in range(g, k - 1):
        cin = t[g - 1] if i == g else x[i - 1]
        c.cx(x[i], y[i])
        c.cx(x[i], cin)
        c.ccx(cin, y[i], x[i])

    cin = t[g - 1] if g == k - 1 else x[k - 2]
    x_last = x[k - 1]
    y_last = y[k - 1]
    c.cx(cin, x_last)
    c.cx(cin, y_last)
    c.and_compute(x_last, y_last, s_hi)
    c.cx(cin, s_hi)
    c.x(s_hi)
    c.cx(prev_a, s_hi)
    c.ccx(ctrl, s_hi, s_lo)
    c.cx(prev_a, s_hi)
    c.x(s_hi)
    c.cx(cin, s_hi)
    c.and_uncompute(x_last, y_last, s_hi)
    c.cx(ctrl, s_hi)
    c.x(prev_a)
    c.ccx(prev_a, s_lo, s_hi)
    c.x(prev_a)
    c.cx(cin, y_last)
    c.ccx(ctrl, x_last, y_last)
    c.cx(cin, x_last)

    for i in range(k - 2, g - 1, -1):
        cin = t[g - 1] if i == g else x[i - 1]
        c.ccx(cin, y[i], x[i])
        c.cx(x[i], y[i])
        c.ccx(ctrl, cin, y[i])
        c.cx(x[i], cin)

    for i in range(g - 1, 0, -1):
        c.cx(t[i - 1], t[i])
        c.and_uncompute(x[i], y[i], t[i])
        c.cx(t[i - 1], y[i])
        c.ccx(ctrl, x[i], y[i])
        c.cx(t[i - 1], x[i])

    c.and_uncompute(x[0], y[0], t[0])
    c.ccx(ctrl, x[0], y[0])


def build(n: int) -> ReversibleCircuit:
    c = ReversibleCircuit(3 * n)
    a = list(range(n))
    s = list(range(n, 3 * n))

    if n == 1:
        c.cx(a[0], s[0])
        return c

    if n == 2:
        c.cx(a[0], s[0])
        c.ccx(a[1], a[0], s[3])
        c.cx(a[1], s[2])
        c.cx(s[3], s[2])
        return c

    if n == 3:
        c.ccx(a[1], a[2], s[5])
        c.cx(a[2], s[4])
        c.cx(s[5], s[4])
        c.ccx(a[0], s[5], s[4])
        c.cx(a[2], a[1])
        c.ccx(a[0], a[1], s[3])
        c.cx(a[2], a[1])
        c.cx(a[1], s[2])
        c.ccx(a[0], a[1], s[2])
        c.cx(a[0], s[0])
        return c

    if n < 12:
        c.and_compute(a[2], a[3], s[7])
        c.cx(a[3], s[6])
        c.cx(s[7], s[6])
        c.ccx(a[1], s[7], s[6])
        c.ccx(a[0], s[7], s[5])
        c.cx(a[3], a[2])
        c.ccx(a[1], a[2], s[5])
        c.cx(a[3], a[2])

        for j in range(4, n):
            zeros = [s[0], s[1], s[2], s[3], s[4]] + s[2 * j + 2 :]
            _c_add_and_finish(
                c,
                a[j],
                a[j - 1],
                a[: j - 1],
                s[j + 1 : 2 * j],
                s[2 * j],
                s[2 * j + 1],
                zeros,
            )

        c.cx(a[0], s[0])
        c.cx(a[1], s[2])
        c.ccx(a[0], a[1], s[2])
        c.cx(a[2], a[1])
        c.ccx(a[0], a[1], s[3])
        c.cx(a[2], a[1])
        c.cx(a[2], s[4])
        c.ccx(a[2], s[2], s[4])
        c.ccx(a[0], a[3], s[4])
        return c

    c.and_compute(a[2], a[3], s[2])
    c.cx(s[2], s[7])
    c.cx(a[3], s[6])
    c.cx(s[7], s[6])
    c.ccx(a[1], s[7], s[6])
    c.cx(a[3], a[2])
    c.and_compute(a[1], a[2], s[1])
    c.cx(a[3], a[2])
    c.cx(s[2], s[1])

    c.and_compute(a[0], s[1], s[3])
    c.cx(s[3], a[1])
    c.cx(s[3], s[6])
    c.and_compute(a[1], s[6], s[4])
    c.cx(s[3], s[4])

    c.cx(s[4], a[2])
    c.cx(s[4], s[7])
    c.and_compute(a[2], s[7], s[9])
    c.cx(s[4], s[9])
    c.x(s[9])
    c.cx(a[3], s[9])
    c.ccx(a[4], s[9], s[8])
    c.cx(a[3], s[9])
    c.x(s[9])
    c.cx(s[4], s[9])
    c.and_uncompute(a[2], s[7], s[9])
    c.cx(a[4], s[9])
    c.x(a[3])
    c.ccx(a[3], s[8], s[9])
    c.x(a[3])
    c.cx(s[4], s[7])
    c.ccx(a[4], a[2], s[7])
    c.cx(s[4], a[2])

    c.cx(s[3], s[4])
    c.and_uncompute(a[1], s[6], s[4])
    c.cx(s[3], s[6])
    c.ccx(a[4], a[1], s[6])
    c.cx(s[3], a[1])
    c.and_uncompute(a[0], s[1], s[3])

    c.cx(s[2], s[1])
    c.cx(a[3], a[2])
    c.and_uncompute(a[1], a[2], s[1])
    c.cx(a[3], a[2])
    c.and_uncompute(a[2], a[3], s[2])

    for j in range(5, n):
        zeros = [s[0], s[1], s[2], s[3], s[4], s[5]] + s[2 * j + 2 :]
        _c_add_and_finish(
            c,
            a[j],
            a[j - 1],
            a[: j - 1],
            s[j + 1 : 2 * j],
            s[2 * j],
            s[2 * j + 1],
            zeros,
        )

    c.cx(a[0], s[0])
    c.cx(a[1], s[2])
    c.ccx(a[0], a[1], s[2])
    c.cx(a[2], a[1])
    c.ccx(a[0], a[1], s[3])
    c.cx(a[2], a[1])
    c.cx(a[2], s[4])
    c.ccx(a[2], s[2], s[4])
    c.ccx(a[0], a[3], s[4])

    c.and_compute(a[2], a[3], s[1])
    c.cx(a[4], s[1])
    c.ccx(a[0], s[1], s[5])
    c.cx(a[4], s[1])
    c.and_uncompute(a[2], a[3], s[1])
    c.cx(a[3], a[2])
    c.ccx(a[1], a[2], s[5])
    c.cx(a[3], a[2])
    return c
