import stim


def solve():
    base = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=3, rounds=2
    )
    coords = base.get_final_qubit_coordinates()
    flat = base.flattened()
    out = stim.Circuit()
    for inst in flat:
        out.append(inst)
        if inst.name == "CX":
            targets = inst.targets_copy()
            pairs = [
                (targets[i].value, targets[i + 1].value)
                for i in range(0, len(targets), 2)
            ]
            out.append("DEPOLARIZE2", targets, 0.001)
            for i in range(len(pairs)):
                for j in range(i + 1, len(pairs)):
                    a = pairs[i][1]
                    b = pairs[j][1]
                    ca = coords[a]
                    cb = coords[b]
                    d2 = sum((x - y) ** 2 for x, y in zip(ca, cb))
                    if abs(d2 - 4.0) < 1e-9:
                        out.append(
                            "CORRELATED_ERROR",
                            [stim.target_z(a), stim.target_z(b)],
                            0.0005,
                        )
    return out
