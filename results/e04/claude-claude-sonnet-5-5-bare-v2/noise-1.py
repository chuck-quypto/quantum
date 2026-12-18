import stim


def solve():
    base = stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=3, rounds=3
    )
    flat = base.flattened()
    out = stim.Circuit()
    x_basis_meas = {"MX", "MRX"}
    other_meas = {"M", "MZ", "MR", "MRZ", "MY", "MRY"}
    for inst in flat:
        name = inst.name
        if name in x_basis_meas or name in other_meas:
            qubits = [t.value for t in inst.targets_copy()]
            err = "Z_ERROR" if name in x_basis_meas else "X_ERROR"
            out.append(err, qubits, 0.01)
            out.append(inst)
        elif name == "CX":
            out.append(inst)
            qubits = [t.value for t in inst.targets_copy()]
            out.append("Z_ERROR", qubits, 0.003)
        else:
            out.append(inst)
    return out
