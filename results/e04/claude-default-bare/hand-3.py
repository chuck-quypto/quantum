import stim


def solve():
    n = 6
    c = stim.Circuit()

    # GHZ preparation: H on qubit 0, then a chain of CX gates,
    # each followed by two-qubit depolarizing noise on the same pair.
    c.append("R", range(n))
    c.append("H", [0])
    for i in range(n - 1):
        c.append("CX", [i, i + 1])
        c.append("DEPOLARIZE2", [i, i + 1], 0.01)

    # Measure the five ZZ parity checks with a single MPP instruction.
    targets = []
    for i in range(n - 1):
        targets.append(stim.target_z(i))
        targets.append(stim.target_combiner())
        targets.append(stim.target_z(i + 1))
    c.append("MPP", targets)

    # One detector per check.
    for i in range(n - 1):
        c.append("DETECTOR", [stim.target_rec(-(n - 1) + i)])

    # Logical observable: X0*X1*X2*X3*X4*X5 parity, measured after the checks.
    xt = []
    for i in range(n):
        if i > 0:
            xt.append(stim.target_combiner())
        xt.append(stim.target_x(i))
    c.append("MPP", xt)
    c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], 0)

    return c


if __name__ == "__main__":
    circuit = solve()
    print(circuit)
    print(circuit.detector_error_model())
