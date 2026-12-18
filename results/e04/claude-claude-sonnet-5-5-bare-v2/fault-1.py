import stim


def solve():
    circuit = stim.Circuit(CIRCUIT_TEXT).flattened()
    count = 0
    basis = {}  # pivot bit -> vector
    redundant = []
    det_index = 0
    for inst in circuit:
        name = inst.name
        if name == "DETECTOR":
            v = 0
            for t in inst.targets_copy():
                v ^= 1 << (count + t.value)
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
        else:
            count += inst.num_measurements
    return sorted(redundant)
