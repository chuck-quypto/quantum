import stim

_MEASUREMENTS = {"M", "MZ", "MX", "MY", "MR", "MRZ", "MRX", "MRY"}


def solve():
    base = stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=3, rounds=3
    ).flattened()

    noisy = stim.Circuit()
    for inst in base:
        name = inst.name
        if name in _MEASUREMENTS:
            # Flip each measured qubit's recorded result with probability 0.01
            # (pure result flip; works for Z- and X-basis, and for measure-reset).
            noisy.append(name, inst.targets_copy(), 0.01)
        elif name in ("CX", "CNOT", "ZCX"):
            noisy.append(inst)
            qubits = []
            seen = set()
            for t in inst.targets_copy():
                if t.is_qubit_target and t.value not in seen:
                    seen.add(t.value)
                    qubits.append(t.value)
            if qubits:
                noisy.append("Z_ERROR", qubits, 0.003)
        else:
            noisy.append(inst)
    return noisy


if __name__ == "__main__":
    c = solve()
    print(c)
    print(c.detector_error_model())
