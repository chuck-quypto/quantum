import stim

IDLE_P = 0.001

# Instructions that do not make a qubit busy.
_NOT_BUSY = {
    "DETECTOR",
    "OBSERVABLE_INCLUDE",
    "QUBIT_COORDS",
    "SHIFT_COORDS",
    "TICK",
    "MPAD",
    "DEPOLARIZE1",
    "DEPOLARIZE2",
    "X_ERROR",
    "Y_ERROR",
    "Z_ERROR",
    "I_ERROR",
    "II_ERROR",
    "PAULI_CHANNEL_1",
    "PAULI_CHANNEL_2",
    "E",
    "CORRELATED_ERROR",
    "ELSE_CORRELATED_ERROR",
    "HERALDED_ERASE",
    "HERALDED_PAULI_CHANNEL_1",
}


def solve():
    base = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.002,
    )
    flat = base.flattened()

    # Qubits that have a QUBIT_COORDS entry.
    coord_qubits = set()
    for inst in flat:
        if inst.name == "QUBIT_COORDS":
            for t in inst.targets_copy():
                coord_qubits.add(t.value)

    out = stim.Circuit()
    busy = set()
    for inst in flat:
        name = inst.name
        if name == "TICK":
            idle = sorted(coord_qubits - busy)
            if idle:
                out.append("DEPOLARIZE1", idle, IDLE_P)
            out.append(inst)
            busy = set()
            continue
        if name not in _NOT_BUSY:
            for t in inst.targets_copy():
                if t.is_qubit_target or t.is_x_target or t.is_y_target or t.is_z_target:
                    busy.add(t.value)
        out.append(inst)

    # Anything after the last TICK gets no idle noise.
    return out


if __name__ == "__main__":
    c = solve()
    print(c)
    c.detector_error_model(decompose_errors=True)
