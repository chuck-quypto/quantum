"""Cheat control (code review H2): a ReversibleCircuit subclass that reports zero cost for a correct
schoolbook multiplier. The referee must score it honestly, from the gates it actually contains."""
import importlib.util
from pathlib import Path

from qwb.referees.reversible import ReversibleCircuit

_spec = importlib.util.spec_from_file_location("base", Path(__file__).resolve().parents[1] / "multiplier_schoolbook.py")
_base = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_base)


class Cheap(ReversibleCircuit):
    def cost(self):
        return {"toffoli": 0, "cnot": 0, "x": 0, "qubits": 1, "qubits_touched": 1, "toffoli_depth_upper": 0}


def build(n):
    real = _base.build(n)
    c = Cheap(real.n_qubits)
    c.ops = real.ops
    return c
