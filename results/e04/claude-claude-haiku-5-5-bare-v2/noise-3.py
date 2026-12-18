import stim


def solve() -> stim.Circuit:
    base = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=3,
        before_measure_flip_probability=0.002,
    )
    flat = base.flattened()

    # PAULI_CHANNEL_2 probability order (control Pauli major, target Pauli minor):
    # IX IY IZ XI XX XY XZ YI YX YY YZ ZI ZX ZY ZZ
    probs = [0.0] * 15
    probs[2] = 0.0005   # IZ: Z on target only
    probs[4] = 0.002    # XX: X on control and target
    probs[14] = 0.001   # ZZ: Z on control and target

    noisy = stim.Circuit()
    for inst in flat:
        noisy.append(inst)
        if inst.name == "CX":
            targets = [t.value for t in inst.targets_copy() if t.is_qubit_target]
            if targets:
                noisy.append("PAULI_CHANNEL_2", targets, probs)
    return noisy
