import stim


def solve() -> stim.Circuit:
    p_data = 0.01
    p_meas = 0.005
    rounds = 3

    # Steane code stabilizers (same supports for X and Z).
    stabs = [[0, 1, 2, 3], [1, 2, 4, 5], [2, 3, 5, 6]]
    data = list(range(7))

    lines = []
    n_meas = 0  # number of measurements emitted so far

    def rec(abs_idx: int) -> str:
        # Convert an absolute measurement index into a relative rec target.
        return f"rec[{abs_idx - n_meas}]"

    lines.append("R " + " ".join(str(q) for q in data))

    prev_z = None
    prev_x = None

    for r in range(rounds):
        lines.append(f"DEPOLARIZE1({p_data}) " + " ".join(str(q) for q in data))

        z_idx = []
        for s in stabs:
            lines.append(f"MPP({p_meas}) " + "*".join(f"Z{q}" for q in s))
            z_idx.append(n_meas)
            n_meas += 1

        x_idx = []
        for s in stabs:
            lines.append(f"MPP({p_meas}) " + "*".join(f"X{q}" for q in s))
            x_idx.append(n_meas)
            n_meas += 1

        # Z stabilizers are deterministic from the start (state is |0...0>).
        for i in range(3):
            targets = [z_idx[i]]
            if prev_z is not None:
                targets.append(prev_z[i])
            lines.append("DETECTOR " + " ".join(rec(t) for t in targets))

        # X stabilizers are random in round 0; deterministic afterwards.
        if prev_x is not None:
            for i in range(3):
                targets = [x_idx[i], prev_x[i]]
                lines.append("DETECTOR " + " ".join(rec(t) for t in targets))

        prev_z = z_idx
        prev_x = x_idx

    # Final transversal Z-basis data measurement.
    lines.append("M " + " ".join(str(q) for q in data))
    data_idx = list(range(n_meas, n_meas + 7))
    n_meas += 7

    # One detector per Z stabilizer: data parity vs. last round's measurement.
    for i in range(3):
        targets = [data_idx[q] for q in stabs[i]] + [prev_z[i]]
        lines.append("DETECTOR " + " ".join(rec(t) for t in targets))

    # Logical observable: Z parity of all seven data qubits.
    lines.append("OBSERVABLE_INCLUDE(0) " + " ".join(rec(t) for t in data_idx))

    return stim.Circuit("\n".join(lines) + "\n")
