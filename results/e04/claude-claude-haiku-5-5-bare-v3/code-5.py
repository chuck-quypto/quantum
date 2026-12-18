import stim

NUM_QUBITS = 14
BLOCK = 7
DATA_NOISE = 0.01
PAIR_NOISE = 0.01
MEAS_NOISE = 0.005

# Steane stabilizer supports (block-local indices), used for both X and Z.
STAB_SUPPORTS = [(0, 1, 2, 3), (1, 2, 4, 5), (2, 3, 5, 6)]


def _offset(block: int) -> int:
    return 0 if block == 0 else BLOCK


class _Builder:
    def __init__(self) -> None:
        self.circuit = stim.Circuit()
        self.num_meas = 0

    def _rec(self, index: int) -> stim.GateTarget:
        # Convert an absolute measurement index to a relative rec target.
        return stim.target_rec(index - self.num_meas)

    def mpp(self, pauli: str, block: int, support) -> int:
        off = _offset(block)
        product = "*".join(f"{pauli}{off + q}" for q in support)
        self.circuit.append_from_stim_program_text(f"MPP({MEAS_NOISE}) {product}")
        self.num_meas += 1
        return self.num_meas - 1

    def measure_all(self) -> int:
        self.circuit.append("M", list(range(NUM_QUBITS)))
        first = self.num_meas
        self.num_meas += NUM_QUBITS
        return first

    def detector(self, indices) -> None:
        self.circuit.append("DETECTOR", [self._rec(i) for i in indices])

    def observable(self, indices, obs_index: int) -> None:
        self.circuit.append(
            "OBSERVABLE_INCLUDE", [self._rec(i) for i in indices], obs_index
        )


def solve() -> stim.Circuit:
    b = _Builder()
    c = b.circuit

    cnot_pairs = [q for i in range(BLOCK) for q in (i, BLOCK + i)]
    all_qubits = list(range(NUM_QUBITS))

    c.append("R", all_qubits)

    # meas[(pauli, block, stab_index, round)] -> absolute measurement index
    meas = {}

    for rnd in (1, 2, 3):
        if rnd > 1:
            c.append("CX", cnot_pairs)
            c.append("DEPOLARIZE2", cnot_pairs, PAIR_NOISE)

        c.append("DEPOLARIZE1", all_qubits, DATA_NOISE)

        # Order: Z(A), X(A), Z(B), X(B), each stabilizer with its own MPP.
        for block in (0, 1):
            for pauli in ("Z", "X"):
                for i, support in enumerate(STAB_SUPPORTS):
                    meas[(pauli, block, i, rnd)] = b.mpp(pauli, block, support)

    # Detectors for the noiseless-deterministic quantities.
    # Round 1: Z stabilizers are deterministic (all qubits start in |0>).
    for block in (0, 1):
        for i in range(3):
            b.detector([meas[("Z", block, i, 1)]])

    # Round 2: Z stabilizers are deterministic on their own.
    for block in (0, 1):
        for i in range(3):
            b.detector([meas[("Z", block, i, 2)]])

    # Round 2 X stabilizers, after the transversal CNOT:
    #   X_A(r2) = X_A(r1) xor X_B(r1), X_B(r2) = X_B(r1).
    for i in range(3):
        b.detector([
            meas[("X", 0, i, 2)],
            meas[("X", 0, i, 1)],
            meas[("X", 1, i, 1)],
        ])
    for i in range(3):
        b.detector([meas[("X", 1, i, 2)], meas[("X", 1, i, 1)]])

    # Round 3 X stabilizers, after the second transversal CNOT:
    #   X_A(r3) = X_A(r1), X_B(r3) = X_B(r1).
    # Round 3 Z stabilizers are only used in the final detectors below.
    for i in range(3):
        b.detector([meas[("X", 0, i, 3)], meas[("X", 0, i, 1)]])
    for i in range(3):
        b.detector([meas[("X", 1, i, 3)], meas[("X", 1, i, 1)]])

    # Final transversal Z-basis measurement of all data qubits.
    m0 = b.measure_all()

    # One detector per Z stabilizer of each block: data parity vs. round 3.
    for block in (0, 1):
        off = _offset(block)
        for i, support in enumerate(STAB_SUPPORTS):
            indices = [m0 + off + q for q in support]
            indices.append(meas[("Z", block, i, 3)])
            b.detector(indices)

    # Observables: Z parity of all of A (0) and all of B (1).
    b.observable([m0 + q for q in range(BLOCK)], 0)
    b.observable([m0 + BLOCK + q for q in range(BLOCK)], 1)

    return c
