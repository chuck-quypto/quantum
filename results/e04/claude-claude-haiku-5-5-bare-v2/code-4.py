import stim

N_ROWS = 3
N_COLS = 3
ROUNDS = 3
P_DEP = 0.01
P_MEAS = 0.005


def _q(r, c):
    return N_COLS * r + c


def solve() -> stim.Circuit:
    all_qubits = list(range(N_ROWS * N_COLS))
    lines = ["R " + " ".join(map(str, all_qubits))]

    n = 0  # total measurement records so far
    z_idx = {}  # (round, r, c) -> record index of Z(r,c)Z(r,c+1)
    x_idx = {}  # (round, r, c) -> record index of X(r,c)X(r+1,c)

    for k in range(ROUNDS):
        lines.append(f"DEPOLARIZE1({P_DEP}) " + " ".join(map(str, all_qubits)))
        for r in range(N_ROWS):
            for c in range(N_COLS - 1):
                lines.append(f"MPP({P_MEAS}) Z{_q(r, c)}*Z{_q(r, c + 1)}")
                z_idx[(k, r, c)] = n
                n += 1
        for r in range(N_ROWS - 1):
            for c in range(N_COLS):
                lines.append(f"MPP({P_MEAS}) X{_q(r, c)}*X{_q(r + 1, c)}")
                x_idx[(k, r, c)] = n
                n += 1

    lines.append("M " + " ".join(map(str, all_qubits)))
    final_idx = {}  # data qubit -> record index
    for q_index in all_qubits:
        final_idx[q_index] = n
        n += 1

    circuit = stim.Circuit("\n".join(lines))
    total = n

    def rec(i):
        return stim.target_rec(i - total)

    # Z stabilizers: product of the three row gauges for column pair (c, c+1).
    # Round 0 is deterministic from the |0> reset; later rounds compare to the previous round.
    for c in range(N_COLS - 1):
        for k in range(ROUNDS):
            targets = [rec(z_idx[(k, r, c)]) for r in range(N_ROWS)]
            if k > 0:
                targets += [rec(z_idx[(k - 1, r, c)]) for r in range(N_ROWS)]
            circuit.append("DETECTOR", targets)

    # X stabilizers: product of the three column gauges for row pair (p, p+1).
    # Round 0 is random, so detectors start at round 1 and compare to the previous round.
    for p in range(N_ROWS - 1):
        for k in range(1, ROUNDS):
            targets = [rec(x_idx[(k, p, c)]) for c in range(N_COLS)]
            targets += [rec(x_idx[(k - 1, p, c)]) for c in range(N_COLS)]
            circuit.append("DETECTOR", targets)

    # Final Z stabilizers: data parity over column pair (c, c+1) vs. the last round's gauges.
    for c in range(N_COLS - 1):
        targets = []
        for r in range(N_ROWS):
            targets.append(rec(final_idx[_q(r, c)]))
            targets.append(rec(final_idx[_q(r, c + 1)]))
        targets += [rec(z_idx[(ROUNDS - 1, r, c)]) for r in range(N_ROWS)]
        circuit.append("DETECTOR", targets)

    # Logical observable: Z parity of column 0 from the final data measurement.
    obs_targets = [rec(final_idx[_q(r, 0)]) for r in range(N_ROWS)]
    circuit.append("OBSERVABLE_INCLUDE", obs_targets, 0)

    return circuit


if __name__ == "__main__":
    print(solve())
