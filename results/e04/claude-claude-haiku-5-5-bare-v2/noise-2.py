import stim

ANNOTATIONS = {"DETECTOR", "OBSERVABLE_INCLUDE"}
NON_BUSY = {"TICK", "QUBIT_COORDS", "SHIFT_COORDS"} | ANNOTATIONS


def _is_noise(inst):
    return stim.gate_data(inst.name).is_noisy_gate


def _busy_qubits(layer):
    busy = set()
    for inst in layer:
        if inst.name in NON_BUSY or _is_noise(inst):
            continue
        for t in inst.targets_copy():
            if t.is_qubit_target:
                busy.add(t.value)
    return busy


def solve():
    base = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.002,
    )
    flat = base.flattened()

    coord_qubits = set()
    for inst in flat:
        if inst.name == "QUBIT_COORDS":
            for t in inst.targets_copy():
                coord_qubits.add(t.value)

    out = stim.Circuit()
    layer = []
    for inst in flat:
        if inst.name == "TICK":
            busy = _busy_qubits(layer)
            for li in layer:
                out += stim.Circuit(str(li))
            idle = sorted(q for q in coord_qubits if q not in busy)
            if idle:
                out.append("DEPOLARIZE1", idle, 0.001)
            out += stim.Circuit("TICK")
            layer = []
        else:
            layer.append(inst)

    # Trailing part after the last TICK: no idle noise.
    for li in layer:
        out += stim.Circuit(str(li))

    return out
