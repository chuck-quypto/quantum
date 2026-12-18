import stim


def solve():
    p = 0.002
    base = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=3)
    flat = base.flattened()
    coords = sorted(flat.get_final_qubit_coordinates().keys())

    # Split into TICK-delimited layers.
    layers = [[]]
    for inst in flat:
        if inst.name == "TICK":
            layers.append([])
        else:
            layers[-1].append(inst)

    # Convert CX layers to H / CZ / H layers.
    new_layers = []
    for layer in layers:
        if any(i.name in ("CX", "CNOT") for i in layer):
            targets_all = []
            pairs = []
            for i in layer:
                ts = [t.value for t in i.targets_copy()]
                if i.name in ("CX", "CNOT"):
                    for k in range(0, len(ts), 2):
                        pairs.extend([ts[k], ts[k + 1]])
                        targets_all.append(ts[k + 1])
            h1 = [stim.CircuitInstruction("H", targets_all)]
            cz = [stim.CircuitInstruction("CZ", pairs)]
            h2 = [stim.CircuitInstruction("H", targets_all)]
            new_layers.extend([h1, cz, h2])
        else:
            new_layers.append(layer)

    annotations = {"DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS", "QUBIT_COORDS", "TICK"}
    out = stim.Circuit()
    n = len(new_layers)
    for idx, layer in enumerate(new_layers):
        used = set()
        has_mr = False
        for inst in layer:
            name = inst.name
            ts = [t.value for t in inst.targets_copy()]
            if name not in annotations:
                used.update(ts)
                gd = stim.gate_data(name)
                if gd.produces_measurements or gd.is_reset:
                    has_mr = True
            if name == "H":
                out.append(inst)
                out.append("DEPOLARIZE1", ts, p / 10)
            elif name == "CZ":
                out.append(inst)
                out.append("DEPOLARIZE2", ts, p)
            elif name in ("M", "MR"):
                out.append("X_ERROR", ts, 5 * p)
                out.append(inst)
                if name == "MR":
                    out.append("X_ERROR", ts, 2 * p)
            elif name in ("MX", "MRX"):
                out.append("Z_ERROR", ts, 5 * p)
                out.append(inst)
                if name == "MRX":
                    out.append("Z_ERROR", ts, 2 * p)
            elif name == "R":
                out.append(inst)
                out.append("X_ERROR", ts, 2 * p)
            elif name == "RX":
                out.append(inst)
                out.append("Z_ERROR", ts, 2 * p)
            else:
                out.append(inst)
        if idx < n - 1:
            idle = [q for q in coords if q not in used]
            if idle:
                out.append("DEPOLARIZE1", idle, 2 * p if has_mr else p / 10)
            out.append("TICK")
    return out
