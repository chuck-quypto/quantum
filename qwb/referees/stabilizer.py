"""Exact referees for stabilizer circuits, built on Stim."""
from __future__ import annotations

import stim


def prepares_stabilizers(circuit: stim.Circuit, stabilizers: list[str]) -> bool:
    """True if the noiseless circuit leaves the qubits in the +1 eigenstate of every listed Pauli string."""
    sim = stim.TableauSimulator()
    sim.do(circuit.without_noise())
    return all(sim.peek_observable_expectation(stim.PauliString(s)) == 1 for s in stabilizers)


def detectors_are_deterministic(circuit: stim.Circuit) -> tuple[bool, str]:
    """A circuit whose detectors fire without noise is wrong, however plausible it looks."""
    try:
        circuit.detector_error_model(decompose_errors=False)
        return True, ""
    except ValueError as e:
        return False, str(e).splitlines()[0][:300]


def graphlike_distance(circuit: stim.Circuit) -> int:
    """Length of the shortest undetected logical error made of graphlike mechanisms.

    This is an upper bound on the true circuit distance and equals it for the
    standard surface and repetition code memory circuits.
    """
    return len(circuit.shortest_graphlike_error(ignore_ungraphlike_errors=True))


def circuit_distance_upper_bound(circuit: stim.Circuit, *, max_seconds_hint: str = "") -> int:
    """Shortest undetected logical error found by Stim's heuristic hyper-error search."""
    err = circuit.search_for_undetectable_logical_errors(
        dont_explore_detection_event_sets_with_size_above=4,
        dont_explore_edges_with_degree_above=4,
        dont_explore_edges_increasing_symptom_degree=True,
    )
    return len(err)
