import stim


def solve():
    p = 0.002
    base = stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=3, rounds=3
    ).flattened()

    # Split into TICK-delimited layers.
    layers = [[]]
    for inst in base:
        if inst.name == "TICK":
            layers.append([])
        else:
            layers[-1].append(inst)

    # Convert CX layers to H / CZ / H.
    new_layers = []
    for layer in layers:
        if any(i.name == "CX" for i in layer):
            pairs = []
            for i in layer:
                if i.name == "CX":
                    pairs += [t.value for t in i.targets_copy()]
            tg = pairs[1::2]
            new_layers.append([stim.CircuitInstruction("H", tg)])
            new_layers.append([stim.CircuitInstruction("CZ", pairs)])
            new_layers.append([stim.CircuitInstruction("H", tg)])
        else:
            new_layers.append(layer)

    # Qubits with coordinates.
    coord_qubits = []
    for inst in base:
        if inst.name == "QUBIT_COORDS":
            for t in inst.targets_copy():
                if t.value not in coord_qubits:
                    coord_qubits.append(t.value)
    coord_qubits.sort()

    mr_names = {"M", "MR", "MX", "R", "RX"}
    out = stim.Circuit()
    n = len(new_layers)
    for idx, layer in enumerate(new_layers):
        touched = set()
        has_mr = False
        for inst in layer:
            name = inst.name
            if name in ("CZ", "H") or name in mr_names:
                qs = [t.value for t in inst.targets_copy()]
                touched.update(qs)
            else:
                out.append(inst)
                continue
            if name in mr_names:
                has_mr = True
            # noise before
            if name in ("M", "MR"):
                out.append("X_ERROR", qs, 5 * p)
            elif name == "MX":
                out.append("Z_ERROR", qs, 5 * p)
            out.append(inst)
            # noise after
            if name == "CZ":
                out.append("DEPOLARIZE2", qs, p)
            elif name == "H":
                out.append("DEPOLARIZE1", qs, p / 10)
            elif name in ("R", "MR"):
                out.append("X_ERROR", qs, 2 * p)
            elif name == "RX":
                out.append("Z_ERROR", qs, 2 * p)
        if idx < n - 1:
            idle = [q for q in coord_qubits if q not in touched]
            if idle:
                out.append("DEPOLARIZE1", idle, 2 * p if has_mr else p / 10)
            out.append("TICK")
    return out
