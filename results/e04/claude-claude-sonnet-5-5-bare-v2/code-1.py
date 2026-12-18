import stim


def solve():
    supports = [[0, 1, 2, 3], [1, 2, 4, 5], [2, 3, 5, 6]]
    n = 7
    lines = ["R " + " ".join(str(q) for q in range(n))]
    z_targets = " ".join("*".join(f"Z{q}" for q in s) for s in supports)
    x_targets = " ".join("*".join(f"X{q}" for q in s) for s in supports)

    for r in range(3):
        lines.append("DEPOLARIZE1(0.01) " + " ".join(str(q) for q in range(n)))
        lines.append(f"MPP(0.005) {z_targets}")
        lines.append(f"MPP(0.005) {x_targets}")
        # After both MPPs: Z_i at rec[-6+i], X_i at rec[-3+i]
        # Previous round: Z_i at rec[-12+i], X_i at rec[-9+i]
        for i in range(3):
            if r == 0:
                lines.append(f"DETECTOR rec[{-6 + i}]")
            else:
                lines.append(f"DETECTOR rec[{-6 + i}] rec[{-12 + i}]")
        if r > 0:
            for i in range(3):
                lines.append(f"DETECTOR rec[{-3 + i}] rec[{-9 + i}]")

    lines.append("M " + " ".join(str(q) for q in range(n)))
    # Data qubit j at rec[-7+j]; last round Z_i at rec[-13+i]
    for i, s in enumerate(supports):
        recs = " ".join(f"rec[{-7 + q}]" for q in s)
        lines.append(f"DETECTOR {recs} rec[{-13 + i}]")
    lines.append(
        "OBSERVABLE_INCLUDE(0) " + " ".join(f"rec[{-7 + q}]" for q in range(n))
    )

    return stim.Circuit("\n".join(lines))
