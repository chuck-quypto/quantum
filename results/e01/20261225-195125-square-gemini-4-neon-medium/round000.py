from qwb.referees.reversible import ReversibleCircuit


def _finish_top_two(
    c: ReversibleCircuit,
    carry: int,
    prev_a: int,
    ctrl: int,
    s_lo: int,
    s_hi: int,
) -> None:
    c.x(carry)
    c.cx(prev_a, carry)
    c.ccx(ctrl, carry, s_lo)
    c.cx(prev_a, carry)
    c.cx(ctrl, s_hi)
    c.ccx(s_lo, carry, s_hi)
    c.x(carry)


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
    g = min(k, len(zeros))
    t = zeros[:g]

    c.and_compute(x[0], y[0], t[0])
    for i in range(1, g):
        c.cx(t[i - 1], x[i])
        c.cx(t[i - 1], y[i])
        c.and_compute(x[i], y[i], t[i])
        c.cx(t[i - 1], t[i])

    for i in range(g, k):
        cin = t[g - 1] if i == g else x[i - 1]
        c.cx(x[i], y[i])
        c.cx(x[i], cin)
        c.ccx(cin, y[i], x[i])

    carry = t[k - 1] if g == k else x[k - 1]
    _finish_top_two(c, carry, prev_a, ctrl, s_lo, s_hi)

    for i in range(k - 1, g - 1, -1):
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

    c.cx(a[0], s[0])
    if n >= 2:
        c.ccx(a[1], a[0], s[3])
        c.cx(a[1], s[2])
        c.cx(s[3], s[2])
    if n >= 3:
        _finish_top_two(c, s[3], a[1], a[2], s[4], s[5])
        c.ccx(a[2], a[0], s[3])
    for j in range(3, n):
        zeros = [s[1]] + s[2 * j + 2 :]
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
    return c
