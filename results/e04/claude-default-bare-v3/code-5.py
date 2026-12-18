import stim

SUPPORTS = [[0, 1, 2, 3], [1, 2, 4, 5], [2, 3, 5, 6]]
ROUNDS = 3


def solve():
    c = stim.Circuit()
    n_meas = 0  # total measurements so far

    def rec(abs_index):
        return stim.target_rec(abs_index - n_meas)

    def mpp(pauli, qubits):
        nonlocal n_meas
        targets = []
        for k, q in enumerate(qubits):
            if k:
                targets.append(stim.target_combiner())
            targets.append(stim.target_x(q) if pauli == "X" else stim.target_z(q))
        c.append("MPP", targets, 0.005)
        n_meas += 1
        return n_meas - 1

    all_qubits = list(range(14))
    c.append("R", all_qubits)

    prev = None
    for r in range(ROUNDS):
        if r > 0:
            pairs = []
            for i in range(7):
                pairs += [i, 7 + i]
            c.append("CX", pairs)
            c.append("DEPOLARIZE2", pairs, 0.01)

        c.append("DEPOLARIZE1", all_qubits, 0.01)

        cur = {}
        cur["ZA"] = [mpp("Z", s) for s in SUPPORTS]
        cur["XA"] = [mpp("X", s) for s in SUPPORTS]
        cur["ZB"] = [mpp("Z", [q + 7 for q in s]) for s in SUPPORTS]
        cur["XB"] = [mpp("X", [q + 7 for q in s]) for s in SUPPORTS]

        if r == 0:
            # Only Z stabilizers are deterministic after reset.
            for i in range(3):
                c.append("DETECTOR", [rec(cur["ZA"][i])])
            for i in range(3):
                c.append("DETECTOR", [rec(cur["ZB"][i])])
        else:
            # Transversal CX A->B: Z_A -> Z_A, X_A -> X_A X_B,
            #                      Z_B -> Z_A Z_B, X_B -> X_B.
            for i in range(3):
                c.append("DETECTOR", [rec(cur["ZA"][i]), rec(prev["ZA"][i])])
            for i in range(3):
                c.append(
                    "DETECTOR",
                    [rec(cur["XA"][i]), rec(prev["XA"][i]), rec(prev["XB"][i])],
                )
            for i in range(3):
                c.append(
                    "DETECTOR",
                    [rec(cur["ZB"][i]), rec(prev["ZB"][i]), rec(prev["ZA"][i])],
                )
            for i in range(3):
                c.append("DETECTOR", [rec(cur["XB"][i]), rec(prev["XB"][i])])

        prev = cur

    # Final data measurement.
    c.append("M", all_qubits)
    data_start = n_meas
    n_meas += 14

    for i, s in enumerate(SUPPORTS):
        c.append(
            "DETECTOR",
            [rec(data_start + q) for q in s] + [rec(prev["ZA"][i])],
        )
    for i, s in enumerate(SUPPORTS):
        c.append(
            "DETECTOR",
            [rec(data_start + 7 + q) for q in s] + [rec(prev["ZB"][i])],
        )

    c.append("OBSERVABLE_INCLUDE", [rec(data_start + q) for q in range(7)], 0)
    c.append("OBSERVABLE_INCLUDE", [rec(data_start + 7 + q) for q in range(7)], 1)

    return c
