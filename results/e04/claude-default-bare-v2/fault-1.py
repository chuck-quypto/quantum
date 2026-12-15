import stim


def solve():
    circuit = stim.Circuit(CIRCUIT_TEXT).flattened()

    # Build each detector's measurement set as a bitmask over absolute measurement indices.
    masks = []
    num_meas = 0
    for inst in circuit:
        name = inst.name
        if name == "DETECTOR":
            mask = 0
            for t in inst.targets_copy():
                if t.is_measurement_record_target:
                    mask ^= 1 << (num_meas + t.value)
            masks.append(mask)
        elif name in ("OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS", "TICK"):
            continue
        else:
            tmp = stim.Circuit()
            tmp.append(inst)
            num_meas += tmp.num_measurements

    # Incremental GF(2) elimination: a detector is redundant if it reduces to zero
    # against the basis built from earlier detectors.
    basis = {}  # leading bit -> reduced vector
    redundant = []
    for k, v in enumerate(masks):
        while v:
            hb = v.bit_length() - 1
            b = basis.get(hb)
            if b is None:
                basis[hb] = v
                break
            v ^= b
        if v == 0:
            redundant.append(k)

    return sorted(redundant)
