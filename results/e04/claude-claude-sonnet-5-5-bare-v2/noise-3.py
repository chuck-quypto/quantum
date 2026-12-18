import stim


def solve():
    base = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=3,
        before_measure_flip_probability=0.002,
    )
    flat = base.flattened()
    out = stim.Circuit()
    # PAULI_CHANNEL_2 order: IX,IY,IZ,XI,XX,XY,XZ,YI,YX,YY,YZ,ZI,ZX,ZY,ZZ
    probs = [0.0] * 15
    probs[4] = 0.002   # XX
    probs[14] = 0.001  # ZZ
    probs[2] = 0.0005  # IZ (Z on target only)
    for inst in flat:
        out.append(inst)
        if inst.name == "CX":
            out.append("PAULI_CHANNEL_2", inst.targets_copy(), probs)
    return out
