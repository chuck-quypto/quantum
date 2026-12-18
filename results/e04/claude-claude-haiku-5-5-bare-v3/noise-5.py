import math

import stim


def solve() -> stim.Circuit:
    base = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=3, rounds=2
    )
    coords = base.get_final_qubit_coordinates()
    flat = base.flattened()

    noisy = stim.Circuit()
    for inst in flat:
        noisy.append(inst)
        if inst.name not in ("CX", "CNOT", "ZCX"):
            continue

        # Depolarize every pair acted on by this CX instruction.
        qubits = [t.value for t in inst.targets_copy()]
        noisy.append("DEPOLARIZE2", qubits, 0.001)

        # Each CX gate in this instruction is a (control, target) pair.
        # Use the target qubit of each gate for the distance check.
        gates = [(g[0].value, g[1].value) for g in inst.target_groups()]
        for i in range(len(gates)):
            for j in range(i + 1, len(gates)):
                a = gates[i][1]
                b = gates[j][1]
                pa = coords[a]
                pb = coords[b]
                dist = math.sqrt(sum((x - y) ** 2 for x, y in zip(pa, pb)))
                if abs(dist - 2.0) < 1e-9:
                    noisy.append(
                        "CORRELATED_ERROR",
                        [stim.target_z(a), stim.target_z(b)],
                        0.0005,
                    )

    return noisy


if __name__ == "__main__":
    print(solve())
