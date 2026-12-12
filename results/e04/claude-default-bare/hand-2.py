import stim


def solve() -> stim.Circuit:
    circuit = stim.Circuit()

    # Prepare logical |00> of the [[4,2,2]] code: the GHZ state
    # (|0000> + |1111>)/sqrt(2), stabilized by XXXX, ZZZZ, Z0*Z1, Z0*Z2.
    circuit.append("R", [0, 1, 2, 3])
    circuit.append("H", [0])
    circuit.append("CX", [0, 1, 0, 2, 0, 3])
    circuit.append("TICK")

    # Noise on all data qubits.
    circuit.append("DEPOLARIZE1", [0, 1, 2, 3], 0.01)
    circuit.append("TICK")

    # Measure the stabilizers XXXX and ZZZZ with MPP.
    xxxx = []
    zzzz = []
    for q in range(4):
        if q:
            xxxx.append(stim.target_combiner())
            zzzz.append(stim.target_combiner())
        xxxx.append(stim.target_x(q))
        zzzz.append(stim.target_z(q))
    circuit.append("MPP", xxxx + zzzz)

    # One detector per stabilizer measurement (both deterministic).
    circuit.append("DETECTOR", [stim.target_rec(-2)], [0, 0, 0])  # XXXX
    circuit.append("DETECTOR", [stim.target_rec(-1)], [1, 0, 0])  # ZZZZ
    circuit.append("TICK")

    # Final data measurement in the Z basis.
    circuit.append("M", [0, 1, 2, 3])

    # Product of the final data measurements compared with the ZZZZ measurement.
    circuit.append(
        "DETECTOR",
        [
            stim.target_rec(-4),
            stim.target_rec(-3),
            stim.target_rec(-2),
            stim.target_rec(-1),
            stim.target_rec(-5),
        ],
        [1, 0, 1],
    )

    # Logical observables: Z0*Z1 and Z0*Z2 from the final data measurements.
    circuit.append(
        "OBSERVABLE_INCLUDE", [stim.target_rec(-4), stim.target_rec(-3)], 0
    )
    circuit.append(
        "OBSERVABLE_INCLUDE", [stim.target_rec(-4), stim.target_rec(-2)], 1
    )

    return circuit


if __name__ == "__main__":
    c = solve()
    print(c)
    # Sanity check: detectors and observables must be deterministic without noise.
    c.detector_error_model()
