import stim


def solve():
    c = stim.Circuit()
    data = list(range(9))

    def q(r, col):
        return 3 * r + col

    # Gauge operators in measurement order (within each round).
    z_gauges = [(q(r, col), q(r, col + 1)) for r in range(3) for col in range(2)]  # index 2*r + col
    x_gauges = [(q(r, col), q(r + 1, col)) for r in range(2) for col in range(3)]  # index 6 + 3*r + col

    def z_stab_meas(base, j):
        # Z stabilizer on columns j, j+1 = product of Z gauges (r, j) for all rows r
        return [base + 2 * r + j for r in range(3)]

    def x_stab_meas(base, i):
        # X stabilizer on rows i, i+1 = product of X gauges (i, col) for all columns
        return [base + 6 + 3 * i + col for col in range(3)]

    def add_detector(abs_indices, total):
        c.append("DETECTOR", [stim.target_rec(a - total) for a in abs_indices])

    rounds = 3
    per_round = 12

    c.append("R", data)

    for k in range(rounds):
        base = per_round * k
        total = per_round * (k + 1)

        c.append("TICK")
        c.append("DEPOLARIZE1", data, 0.01)

        for a, b in z_gauges:
            c.append(
                "MPP",
                [stim.target_z(a), stim.target_combiner(), stim.target_z(b)],
                0.005,
            )
        for a, b in x_gauges:
            c.append(
                "MPP",
                [stim.target_x(a), stim.target_combiner(), stim.target_x(b)],
                0.005,
            )

        # Z stabilizers: deterministic from the first round (qubits start in |0>).
        for j in range(2):
            idx = z_stab_meas(base, j)
            if k > 0:
                idx += z_stab_meas(base - per_round, j)
            add_detector(idx, total)

        # X stabilizers: random in the first round, compared with the previous round afterwards.
        if k > 0:
            for i in range(2):
                idx = x_stab_meas(base, i) + x_stab_meas(base - per_round, i)
                add_detector(idx, total)

    # Final data measurement.
    c.append("TICK")
    c.append("M", data)
    final_base = per_round * rounds
    total = final_base + 9
    last_base = per_round * (rounds - 1)

    for j in range(2):
        idx = [final_base + q(r, col) for r in range(3) for col in (j, j + 1)]
        idx += z_stab_meas(last_base, j)
        add_detector(idx, total)

    # Logical observable: Z parity of column 0.
    c.append(
        "OBSERVABLE_INCLUDE",
        [stim.target_rec(final_base + q(r, 0) - total) for r in range(3)],
        0,
    )

    return c
