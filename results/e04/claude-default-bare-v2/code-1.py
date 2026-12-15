import stim

SUPPORTS = [[0, 1, 2, 3], [1, 2, 4, 5], [2, 3, 5, 6]]
ROUNDS = 3


def solve() -> stim.Circuit:
    lines = ["R 0 1 2 3 4 5 6"]
    n_stab = len(SUPPORTS)
    per_round = 2 * n_stab  # 3 Z then 3 X measurements

    for r in range(ROUNDS):
        lines.append("DEPOLARIZE1(0.01) 0 1 2 3 4 5 6")
        for basis in ("Z", "X"):
            for supp in SUPPORTS:
                product = "*".join(f"{basis}{q}" for q in supp)
                lines.append(f"MPP(0.005) {product}")
        if r == 0:
            # Only Z stabilizers are deterministic after reset to |0>.
            for j in range(n_stab):
                lines.append(f"DETECTOR rec[{-per_round + j}]")
        else:
            # Both Z and X stabilizers compare with the previous round.
            for j in range(per_round):
                lines.append(
                    f"DETECTOR rec[{-per_round + j}] rec[{-2 * per_round + j}]"
                )

    lines.append("M 0 1 2 3 4 5 6")
    for j, supp in enumerate(SUPPORTS):
        data = " ".join(f"rec[{-7 + q}]" for q in supp)
        last_z = f"rec[{-7 - per_round + j}]"
        lines.append(f"DETECTOR {data} {last_z}")
    obs = " ".join(f"rec[{-7 + q}]" for q in range(7))
    lines.append(f"OBSERVABLE_INCLUDE(0) {obs}")

    return stim.Circuit("\n".join(lines))


if __name__ == "__main__":
    c = solve()
    print(c)
    print(c.detector_error_model())
