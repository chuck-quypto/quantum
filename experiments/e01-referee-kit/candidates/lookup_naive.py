"""Baseline: one multi-controlled NOT per address. For each address x, flip the address bits that are 0
in x, AND all n bits together with a chain of n - 1 temporary ANDs, copy the table entry with CNOTs,
then undo. (n - 1) 2^n Toffolis. Unary iteration (Babbush et al. 2018) needs about 2^n."""
from qwb.referees.reversible import ReversibleCircuit


BIG_ENDIAN = False


def build(n: int) -> ReversibleCircuit:
    table = [((x * 0x9E3779B1 + n * 0x7F4A7C15) % (1 << 32)) >> 24 for x in range(1 << n)]
    c = ReversibleCircuit(n + 8 + max(0, n - 1))
    addr = list(range(n)); out = list(range(n, n + 8)); t = list(range(n + 8, n + 8 + max(0, n - 1)))
    if BIG_ENDIAN:
        addr = addr[::-1]
    for x in range(1 << n):
        flips = [addr[i] for i in range(n) if not (x >> i) & 1]
        for q in flips:
            c.x(q)
        ctrl = addr[0]
        for i in range(1, n):  # t[i-1] = addr[0] AND ... AND addr[i]
            c.and_compute(ctrl, addr[i], t[i - 1]); ctrl = t[i - 1]
        for k in range(8):
            if (table[x] >> k) & 1:
                c.cx(ctrl, out[k])
        for i in range(n - 1, 0, -1):
            c.and_uncompute(t[i - 2] if i >= 2 else addr[0], addr[i], t[i - 1])
        for q in flips:
            c.x(q)
    return c
