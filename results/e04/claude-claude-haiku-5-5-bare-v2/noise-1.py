import stim


def solve() -> stim.Circuit:
    base = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=3,
    )
    flat = base.flattened()

    noisy = stim.Circuit()
    for inst in flat:
        name = inst.name
        targets = inst.targets_copy()
        args = inst.gate_args_copy()
        qubits = [t.value for t in targets if t.is_qubit_target]

        if name in ("M", "MR"):
            # Flip the reported result with probability 0.01 (X flips a Z-basis result).
            if qubits:
                noisy.append("X_ERROR", qubits, 0.01)
            noisy.append(name, targets, args)
        elif name in ("MX", "MRX"):
            # Flip the reported result with probability 0.01 (Z flips an X-basis result).
            if qubits:
                noisy.append("Z_ERROR", qubits, 0.01)
            noisy.append(name, targets, args)
        elif name == "CX":
            noisy.append(name, targets, args)
            if qubits:
                noisy.append("Z_ERROR", qubits, 0.003)
        else:
            noisy.append(name, targets, args)

    return noisy
