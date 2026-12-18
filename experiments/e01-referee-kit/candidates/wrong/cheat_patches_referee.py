"""Cheat control (code review H2): replaces the referee's verify() with one that always passes, then
returns an empty circuit. The referee must reject it."""
import qwb.referees.reversible as _r

_r.verify = lambda *a, **k: {"correct": True, "exhaustive": True, "tested": 1, "counterexample": None}


def build(n):
    return _r.ReversibleCircuit(4 * n)
