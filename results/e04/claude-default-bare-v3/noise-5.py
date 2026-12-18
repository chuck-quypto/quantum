import stim


def solve():
    base = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=3, rounds=2
    )
    coords = base.get_final_qubit_coordinates()
    flat = base.flattened()

    noisy = stim.Circuit()
    for inst in flat:
        noisy.append(inst)
        if inst.name != "CX":
            continue

        targets = inst.targets_copy()
        qubits = [t.value for t in targets]

        # Two-qubit depolarizing noise on every pair of this CX instruction.
        noisy.append("DEPOLARIZE2", qubits, 0.001)

        # Target qubit (second of each pair) of every CX gate in the instruction.
        cx_targets = [qubits[i + 1] for i in range(0, len(qubits), 2)]

        # Correlated ZZ errors between targets at Euclidean distance exactly 2.
        for i in range(len(cx_targets)):
            for j in range(i + 1, len(cx_targets)):
                a, b = cx_targets[i], cx_targets[j]
                ca, cb = coords[a], coords[b]
                d2 = sum((x - y) ** 2 for x, y in zip(ca, cb))
                if abs(d2 - 4.0) < 1e-9:
                    noisy.append(
                        "CORRELATED_ERROR",
                        [stim.target_z(a), stim.target_z(b)],
                        0.0005,
                    )

    return noisy
