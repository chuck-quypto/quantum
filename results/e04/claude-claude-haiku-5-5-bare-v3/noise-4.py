import stim

P = 0.002
MEASURE_NAMES = {"M", "MX", "MY", "MZ", "MR", "MRX", "MRY", "MRZ"}
RESET_NAMES = {"R", "RX", "RY", "RZ"}


def _qubits(inst):
    return [t.value for t in inst.targets_copy() if t.is_qubit_target]


def _split_layers(circuit):
    """Split a flat circuit into (layer, terminated_by_TICK) pairs."""
    layers = []
    cur = stim.Circuit()
    for inst in circuit:
        if inst.name == "TICK":
            layers.append((cur, True))
            cur = stim.Circuit()
        else:
            cur.append(inst)
    if len(cur) > 0:
        layers.append((cur, False))
    return layers


def _convert_cx(layer, terminated):
    """Rewrite a CX layer as H / CZ / H sub-layers."""
    pre = stim.Circuit()
    pairs = []
    targets = []
    for inst in layer:
        if inst.name == "CX":
            t = [x.value for x in inst.targets_copy()]
            pairs.extend(t)
            targets.extend(t[1::2])
        else:
            pre.append(inst)

    h1 = pre
    h1.append("H", targets)
    cz = stim.Circuit()
    cz.append("CZ", pairs)
    h2 = stim.Circuit()
    h2.append("H", targets)
    return [(h1, True), (cz, True), (h2, terminated)]


def _noisy_layer(layer, terminated, coord_qubits, out):
    touched = set()
    has_mr = False
    for inst in layer:
        if inst.name in MEASURE_NAMES or inst.name in RESET_NAMES:
            has_mr = True
        if inst.name != "QUBIT_COORDS":
            touched.update(_qubits(inst))

    for inst in layer:
        name = inst.name
        qs = _qubits(inst)
        if name == "CZ":
            out.append(inst)
            out.append("DEPOLARIZE2", qs, P)
        elif name == "H":
            out.append(inst)
            out.append("DEPOLARIZE1", qs, P / 10)
        elif name == "M":
            out.append("X_ERROR", qs, 5 * P)
            out.append(inst)
        elif name == "MR":
            out.append("X_ERROR", qs, 5 * P)
            out.append(inst)
            out.append("X_ERROR", qs, 2 * P)
        elif name == "MX":
            out.append("Z_ERROR", qs, 5 * P)
            out.append(inst)
        elif name == "R":
            out.append(inst)
            out.append("X_ERROR", qs, 2 * P)
        elif name == "RX":
            out.append(inst)
            out.append("Z_ERROR", qs, 2 * P)
        else:
            out.append(inst)

    if terminated:
        rate = 2 * P if has_mr else P / 10
        idle = sorted(q for q in coord_qubits if q not in touched)
        if idle:
            out.append("DEPOLARIZE1", idle, rate)
        out.append("TICK")


def solve():
    base = stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=3, rounds=3
    ).flattened()

    coord_qubits = set()
    for inst in base:
        if inst.name == "QUBIT_COORDS":
            coord_qubits.update(t.value for t in inst.targets_copy())

    out = stim.Circuit()
    for layer, terminated in _split_layers(base):
        if any(inst.name == "CX" for inst in layer):
            subs = _convert_cx(layer, terminated)
        else:
            subs = [(layer, terminated)]
        for sub, term in subs:
            _noisy_layer(sub, term, coord_qubits, out)
    return out
