import stim


def solve():
    return stim.Circuit("""
R 0 1 2 3
MPP X0*X1*X2*X3 Z0*Z1*Z2*Z3
DETECTOR rec[-1]
DEPOLARIZE1(0.01) 0 1 2 3
MPP X0*X1*X2*X3 Z0*Z1*Z2*Z3
DETECTOR rec[-2] rec[-4]
DETECTOR rec[-1] rec[-3]
M 0 1 2 3
DETECTOR rec[-1] rec[-2] rec[-3] rec[-4] rec[-5]
OBSERVABLE_INCLUDE(0) rec[-4] rec[-3]
""")
