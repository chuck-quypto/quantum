import stim


def solve():
    circuit = stim.Circuit(CIRCUIT_TEXT)

    basis = {}          # pivot bit -> reduced measurement bitmask
    redundant = []
    num_meas = 0        # measurements seen so far
    det_index = 0       # DETECTOR instructions seen so far

    for inst in circuit.flattened():
        if inst.gate_data.produces_measurements:
            num_meas += len(inst.targets_copy())
            continue
        if inst.name != "DETECTOR":
            continue

        # Build this detector's measurement set as a GF(2) bitmask.
        vec = 0
        for t in inst.targets_copy():
            if t.is_measurement_record_target:
                abs_idx = num_meas + t.value  # t.value is negative
                vec ^= 1 << abs_idx

        # Reduce against earlier detectors' basis.
        v = vec
        while v:
            p = v.bit_length() - 1
            if p in basis:
                v ^= basis[p]
            else:
                basis[p] = v
                break

        if v == 0:
            redundant.append(det_index)

        det_index += 1

    return sorted(redundant)
