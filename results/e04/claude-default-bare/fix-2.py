import stim


def solve():
    return stim.Circuit("""
R 0 1 2 3 4
TICK
X_ERROR(0.02) 0 2 4
CX 0 1 2 3
TICK
CX 2 1 4 3
TICK
MR 1 3
DETECTOR(1, 0) rec[-2]
DETECTOR(3, 0) rec[-1]
X_ERROR(0.02) 0 2 4
M 0 2 4
DETECTOR(1, 1) rec[-3] rec[-2] rec[-5]
DETECTOR(3, 1) rec[-2] rec[-1] rec[-4]
OBSERVABLE_INCLUDE(0) rec[-1]
""")
