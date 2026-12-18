import stim


def solve():
    base = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.002,
    )
    flat = base.flattened()
    coord_qubits = sorted(flat.get_final_qubit_coordinates().keys())

    ignored = {
        "DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS", "TICK",
        "DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR", "Y_ERROR", "Z_ERROR",
        "PAULI_CHANNEL_1", "PAULI_CHANNEL_2", "CORRELATED_ERROR",
        "ELSE_CORRELATED_ERROR",
    }

    def is_noise_only(name):
        if name in ignored:
            return True
        try:
            g = stim.gate_data(name)
            return g.is_noisy_gate and not g.produces_measurements
        except Exception:
            return False

    out = stim.Circuit()
    busy = set()
    for inst in flat:
        name = inst.name
        if name == "TICK":
            idle = [q for q in coord_qubits if q not in busy]
            if idle:
                out.append("DEPOLARIZE1", idle, 0.001)
            out.append("TICK")
            busy = set()
            continue
        out.append(inst)
        if not is_noise_only(name):
            for t in inst.targets_copy():
                if t.is_measurement_record_target or t.is_sweep_bit_target or t.is_combiner:
                    continue
                busy.add(t.value)
    return out
