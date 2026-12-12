import stim


def solve() -> stim.Circuit:
    data = [0, 2, 4, 6, 8]
    anc = [1, 3, 5, 7]
    rounds = 4
    p = 0.02

    c = stim.Circuit()
    for q in range(9):
        c.append("QUBIT_COORDS", [q], [q])

    # Prepare data qubits in |+>, ancillas in |+> as well.
    c.append("RX", data)
    c.append("RX", anc)
    c.append("TICK")

    for r in range(rounds):
        # Phase-flip noise on data at the start of each round.
        c.append("Z_ERROR", data, p)
        c.append("TICK")

        # Measure X_a X_b on neighbouring data qubits: ancilla in |+> is the
        # control of CX gates onto both neighbours, then measured in X basis.
        c.append("CX", [t for a in anc for t in (a, a - 1)])
        c.append("TICK")
        c.append("CX", [t for a in anc for t in (a, a + 1)])
        c.append("TICK")

        # Measure and reset ancillas in the X basis.
        c.append("MRX", anc)

        for i, a in enumerate(anc):
            k = -len(anc) + i
            if r == 0:
                c.append("DETECTOR", [stim.target_rec(k)], [a, r])
            else:
                c.append(
                    "DETECTOR",
                    [stim.target_rec(k), stim.target_rec(k - len(anc))],
                    [a, r],
                )
        c.append("TICK")

    # Final X-basis measurement of the data qubits.
    c.append("MX", data)

    # Final detector layer: product of neighbouring data measurements
    # compared with the last ancilla measurement of that check.
    nd = len(data)
    na = len(anc)
    for i, a in enumerate(anc):
        c.append(
            "DETECTOR",
            [
                stim.target_rec(-nd + i),
                stim.target_rec(-nd + i + 1),
                stim.target_rec(-nd - na + i),
            ],
            [a, rounds],
        )

    # Logical X observable: X on a single data qubit (qubit 0).
    c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-nd)], 0)

    return c


if __name__ == "__main__":
    circuit = solve()
    print(circuit)
    circuit.detector_error_model(decompose_errors=True)
