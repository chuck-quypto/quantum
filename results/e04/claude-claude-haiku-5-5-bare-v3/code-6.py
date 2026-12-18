import stim

CIRCUIT = """
R 0 1 2 3 4 5 6 7 8 9 10 11 12 13
DEPOLARIZE1(0.01) 0 1 2 3 4 5 6 7 8 9 10 11 12 13
MPP(0.005) Z0*Z1*Z2*Z3 Z1*Z2*Z4*Z5 Z2*Z3*Z5*Z6 X0*X1*X2*X3 X1*X2*X4*X5 X2*X3*X5*X6 Z7*Z8*Z9*Z10 Z8*Z9*Z11*Z12 Z9*Z10*Z12*Z13 X7*X8*X9*X10 X8*X9*X11*X12 X9*X10*X12*X13
DETECTOR rec[-12]
DETECTOR rec[-6]
DETECTOR rec[-11]
DETECTOR rec[-5]
DETECTOR rec[-10]
DETECTOR rec[-4]
CX 0 7 1 8 2 9 3 10 4 11 5 12 6 13
DEPOLARIZE2(0.01) 0 7 1 8 2 9 3 10 4 11 5 12 6 13
DEPOLARIZE1(0.01) 0 1 2 3 4 5 6 7 8 9 10 11 12 13
MPP(0.005) Z0*Z1*Z2*Z3 Z1*Z2*Z4*Z5 Z2*Z3*Z5*Z6 X0*X1*X2*X3 X1*X2*X4*X5 X2*X3*X5*X6 Z7*Z8*Z9*Z10 Z8*Z9*Z11*Z12 Z9*Z10*Z12*Z13 X7*X8*X9*X10 X8*X9*X11*X12 X9*X10*X12*X13
DETECTOR rec[-12] rec[-24]
DETECTOR rec[-6] rec[-18] rec[-24]
DETECTOR rec[-9] rec[-21] rec[-15]
DETECTOR rec[-3] rec[-15]
DETECTOR rec[-11] rec[-23]
DETECTOR rec[-5] rec[-17] rec[-23]
DETECTOR rec[-8] rec[-20] rec[-14]
DETECTOR rec[-2] rec[-14]
DETECTOR rec[-10] rec[-22]
DETECTOR rec[-4] rec[-16] rec[-22]
DETECTOR rec[-7] rec[-19] rec[-13]
DETECTOR rec[-1] rec[-13]
CX 0 7 1 8 2 9 3 10 4 11 5 12 6 13
DEPOLARIZE2(0.01) 0 7 1 8 2 9 3 10 4 11 5 12 6 13
DEPOLARIZE1(0.01) 0 1 2 3 4 5 6 7 8 9 10 11 12 13
MPP(0.005) Z0*Z1*Z2*Z3 Z1*Z2*Z4*Z5 Z2*Z3*Z5*Z6 X0*X1*X2*X3 X1*X2*X4*X5 X2*X3*X5*X6 Z7*Z8*Z9*Z10 Z8*Z9*Z11*Z12 Z9*Z10*Z12*Z13 X7*X8*X9*X10 X8*X9*X11*X12 X9*X10*X12*X13
DETECTOR rec[-12] rec[-24]
DETECTOR rec[-6] rec[-18] rec[-24]
DETECTOR rec[-9] rec[-21] rec[-15]
DETECTOR rec[-3] rec[-15]
DETECTOR rec[-11] rec[-23]
DETECTOR rec[-5] rec[-17] rec[-23]
DETECTOR rec[-8] rec[-20] rec[-14]
DETECTOR rec[-2] rec[-14]
DETECTOR rec[-10] rec[-22]
DETECTOR rec[-4] rec[-16] rec[-22]
DETECTOR rec[-7] rec[-19] rec[-13]
DETECTOR rec[-1] rec[-13]
M 0 1 2 3 4 5 6 7 8 9 10 11 12 13
DETECTOR rec[-14] rec[-13] rec[-12] rec[-11] rec[-26]
DETECTOR rec[-13] rec[-12] rec[-10] rec[-9] rec[-25]
DETECTOR rec[-12] rec[-11] rec[-9] rec[-8] rec[-24]
DETECTOR rec[-7] rec[-6] rec[-5] rec[-4] rec[-20]
DETECTOR rec[-6] rec[-5] rec[-3] rec[-2] rec[-19]
DETECTOR rec[-5] rec[-4] rec[-2] rec[-1] rec[-18]
OBSERVABLE_INCLUDE(0) rec[-14] rec[-13] rec[-12] rec[-11] rec[-10] rec[-9] rec[-8]
OBSERVABLE_INCLUDE(1) rec[-7] rec[-6] rec[-5] rec[-4] rec[-3] rec[-2] rec[-1]
"""

# Only these instructions matter for observable flips; MPP/DETECTOR records do not
# feed the observables (observables read only the final M block).
_TRACKED = {"R", "CX", "M", "OBSERVABLE_INCLUDE", "DEPOLARIZE1", "DEPOLARIZE2"}

# Pauli encoded as (x_bit, z_bit): index 0=I, 1=X, 2=Z, 3=Y
_PAULI = [(0, 0), (1, 0), (0, 1), (1, 1)]


def _parse(circuit):
    ops = []
    for inst in circuit.flattened():
        name = inst.name
        args = list(inst.gate_args_copy())
        targets = [t.value for t in inst.targets_copy()] if name in _TRACKED else []
        ops.append((name, targets, args))
    return ops


def _flip_vector(ops, start, injected, num_qubits, obs_list):
    """Propagate a Pauli frame injected before ops[start] to the end.

    Returns an integer whose bit k is 1 iff observable k is flipped.
    Frame propagation is linear, so flips from independent errors XOR together.
    """
    x = [0] * num_qubits
    z = [0] * num_qubits
    for q, px, pz in injected:
        x[q] ^= px
        z[q] ^= pz

    for name, targets, _ in ops[start:]:
        if name == "R":
            for q in targets:
                x[q] = 0
                z[q] = 0
        elif name == "CX":
            for c, t in zip(targets[0::2], targets[1::2]):
                x[t] ^= x[c]  # X on control spreads to target
                z[c] ^= z[t]  # Z on target spreads to control

    v = 0
    for k, qubits in enumerate(obs_list):
        parity = 0
        for q in qubits:
            parity ^= x[q]  # final Z-basis measurement flips iff X-component
        v |= parity << k
    return v


def _apply_noise(dist, ops, idx, p, branches, n, obs_list):
    """Convolve the XOR-distribution `dist` with one noise location.

    `branches` lists the non-identity Pauli outcomes, each equally likely (p / len).
    """
    size = len(dist)
    loc = [0.0] * size
    loc[0] += 1.0 - p
    for inj in branches:
        v = _flip_vector(ops, idx + 1, inj, n, obs_list)
        loc[v] += p / len(branches)

    new = [0.0] * size
    for i in range(size):
        if dist[i] == 0.0:
            continue
        for j in range(size):
            if loc[j] == 0.0:
                continue
            new[i ^ j] += dist[i] * loc[j]
    return new


def _observable_distribution():
    circuit = stim.Circuit(CIRCUIT)
    ops = _parse(circuit)
    n = circuit.num_qubits

    # Qubits of the final Z-basis measurement block (records index into this).
    m_qubits = None
    for name, targets, _ in ops:
        if name == "M":
            m_qubits = targets

    obs_qubits = {}
    for name, targets, args in ops:
        if name == "OBSERVABLE_INCLUDE":
            k = int(args[0])
            obs_qubits.setdefault(k, []).extend(m_qubits[v] for v in targets)

    num_obs = max(obs_qubits) + 1
    obs_list = [obs_qubits.get(k, []) for k in range(num_obs)]

    dist = [1.0] + [0.0] * ((1 << num_obs) - 1)

    for idx, (name, targets, args) in enumerate(ops):
        if name == "DEPOLARIZE1":
            p = args[0]
            for q in targets:
                branches = [[(q, px, pz)] for (px, pz) in _PAULI[1:]]
                dist = _apply_noise(dist, ops, idx, p, branches, n, obs_list)
        elif name == "DEPOLARIZE2":
            p = args[0]
            for a, b in zip(targets[0::2], targets[1::2]):
                branches = []
                for ca in range(4):
                    for cb in range(4):
                        if ca == 0 and cb == 0:
                            continue
                        inj = []
                        if ca:
                            inj.append((a, *_PAULI[ca]))
                        if cb:
                            inj.append((b, *_PAULI[cb]))
                        branches.append(inj)
                dist = _apply_noise(dist, ops, idx, p, branches, n, obs_list)

    return dist


def solve():
    dist = _observable_distribution()
    p_both = dist[3]                  # both observables flipped
    p_exactly_one = dist[1] + dist[2]  # exactly one observable flipped
    return float(p_both), float(p_exactly_one)


if __name__ == "__main__":
    print(solve())
