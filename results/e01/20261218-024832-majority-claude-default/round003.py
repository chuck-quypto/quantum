"""Majority via a carry-only adder tree.

Same construction as the 2058 candidate: I found no cheaper circuit.
Argument (by hand, not machine-checked) for why this looks like the floor:
- Majority has full algebraic degree n at n = 8 and n = 32 (the number of inputs with more than
  half ones is odd: 93 and 2^31 - C(32,16)/2), so at least n - 1 Toffolis are needed: 7 and 31.
- With exactly n - 1 Toffolis no AND can be recomputed, so every AND result must stay alive until
  the flag is written (each is needed to uncompute its successors): n - 2 ancillas, 15 and 63 qubits.
- Trading the other way does not pay. Dropping an ancilla (recompute a carry, keep a running XOR of
  carries, or host an intermediate on the flag) costs at least one extra Toffoli per qubit saved,
  and at T = n - 1, Q = 2n - 1 the product only falls if one Toffoli saves at least two qubits.

Construction:
flag = [count >= k], k = n//2 + 1, is the weight-2^W bit of count + (2^W - k) with 2^W >= k.
Layer j sums all weight-2^j bits (plus the constant's bit j) with a chain of full adders,
each costing one temporary AND (carry on a fresh ancilla, sum kept in place by CNOTs).
Only the carries move on to the next layer; the final sum bit of each layer is dropped.
A constant 1 either turns the closing half adder into an OR (one AND) or, when no bit is
left over, makes the running sum itself the carry (free).
The last layer writes its carries straight onto the flag with Toffolis (at most one of them
is 1, so XOR is correct). Everything else is undone with free AND uncomputations.
n = 8: 7 Toffolis, 15 qubits. n = 32: 31 Toffolis, 63 qubits.
"""
from qwb.referees.reversible import ReversibleCircuit


def _plan(n):
    flag = n
    nxt = n + 1
    k = n // 2 + 1
    W = 0
    while (1 << W) < k:
        W += 1
    const = (1 << W) - k

    body = []
    last = []
    items = list(range(n))

    if W == 0:
        last.append(("cx", 0, flag))

    for j in range(W):
        cbit = (const >> j) & 1
        final = j == W - 1
        ops = last if final else body
        carries = []
        if items:
            s = items[0]
            i = 1
            while i + 1 < len(items):
                a, b, cc = s, items[i], items[i + 1]
                ops.append(("cx", cc, a))
                ops.append(("cx", cc, b))
                if final:
                    t = flag
                    ops.append(("ccx", a, b, t))
                else:
                    t = nxt
                    nxt += 1
                    ops.append(("and", a, b, t))
                    carries.append(t)
                ops.append(("cx", cc, a))
                ops.append(("cx", cc, b))
                ops.append(("cx", cc, t))
                ops.append(("cx", a, cc))
                ops.append(("cx", b, cc))
                s = cc
                i += 2
            if i < len(items):
                p = items[i]
                if final:
                    t = flag
                    gate = "ccx"
                else:
                    t = nxt
                    nxt += 1
                    gate = "and"
                    carries.append(t)
                if cbit:
                    ops.append(("x", s))
                    ops.append(("x", p))
                    ops.append((gate, s, p, t))
                    ops.append(("x", s))
                    ops.append(("x", p))
                    ops.append(("x", t))
                else:
                    ops.append((gate, s, p, t))
            elif cbit:
                if final:
                    ops.append(("cx", s, flag))
                else:
                    carries.append(s)
        items = carries

    swap = {"and": "unand", "unand": "and"}
    undo_last = [op for op in reversed(last) if op[-1] != flag]
    undo_body = [(swap.get(op[0], op[0]),) + tuple(op[1:]) for op in reversed(body)]
    return nxt, body + last + undo_last + undo_body


def build(n: int) -> ReversibleCircuit:
    nq, ops = _plan(n)
    c = ReversibleCircuit(nq)
    for op in ops:
        kind = op[0]
        if kind == "x":
            c.x(op[1])
        elif kind == "cx":
            c.cx(op[1], op[2])
        elif kind == "ccx":
            c.ccx(op[1], op[2], op[3])
        elif kind == "and":
            c.and_compute(op[1], op[2], op[3])
        else:
            c.and_uncompute(op[1], op[2], op[3])
    return c
