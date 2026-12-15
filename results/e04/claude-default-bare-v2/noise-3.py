import stim


def solve():
    base = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=3,
        before_measure_flip_probability=0.002,
    )
    flat = base.flattened()

    # PAULI_CHANNEL_2 argument order:
    # IX, IY, IZ, XI, XX, XY, XZ, YI, YX, YY, YZ, ZI, ZX, ZY, ZZ
    # (first letter acts on the first qubit of each pair = control,
    #  second letter on the second qubit = target)
    probs = [0.0] * 15
    probs[2] = 0.0005   # IZ: Z on target only
    probs[4] = 0.002    # XX: X on both
    probs[14] = 0.001   # ZZ: Z on both

    noisy = stim.Circuit()
    for inst in flat:
        noisy.append(inst)
        if inst.name == "CX":
            noisy.append("PAULI_CHANNEL_2", inst.targets_copy(), probs)
    return noisy


if __name__ == "__main__":
    c = solve()
    print(c)
    print(c.detector_error_model())
