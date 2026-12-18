import stim


def solve():
    lines = []
    count = 0  # total measurements so far

    def q(r, c):
        return 3 * r + c

    def det(abs_idx):
        offs = " ".join(f"rec[{i - count}]" for i in abs_idx)
        lines.append(f"DETECTOR {offs}")

    lines.append("R " + " ".join(str(i) for i in range(9)))

    prev_z = None  # prev_z[s] -> list of abs indices (the Z stabilizer's gauges)
    prev_x = None

    for rnd in range(3):
        lines.append("DEPOLARIZE1(0.01) " + " ".join(str(i) for i in range(9)))

        # Z gauges: horizontal neighbours
        zg = {}
        for r in range(3):
            for c in range(2):
                lines.append(f"MPP(0.005) Z{q(r, c)}*Z{q(r, c + 1)}")
                zg[(r, c)] = count
                count += 1

        # X gauges: vertical neighbours
        xg = {}
        for c in range(3):
            for r in range(2):
                lines.append(f"MPP(0.005) X{q(r, c)}*X{q(r + 1, c)}")
                xg[(c, r)] = count
                count += 1

        # Z stabilizers: columns s and s+1 = product of the 3 Z gauges between them
        cur_z = [[zg[(r, s)] for r in range(3)] for s in range(2)]
        # X stabilizers: rows t and t+1 = product of the 3 X gauges across them
        cur_x = [[xg[(c, t)] for c in range(3)] for t in range(2)]

        for s in range(2):
            if prev_z is None:
                det(cur_z[s])
            else:
                det(cur_z[s] + prev_z[s])
        if prev_x is not None:
            for t in range(2):
                det(cur_x[t] + prev_x[t])

        prev_z, prev_x = cur_z, cur_x

    # Final data measurement
    lines.append("M " + " ".join(str(i) for i in range(9)))
    data_start = count
    count += 9

    for s in range(2):
        data = [data_start + q(r, c) for r in range(3) for c in (s, s + 1)]
        det(data + prev_z[s])

    obs = " ".join(f"rec[{data_start + q(r, 0) - count}]" for r in range(3))
    lines.append(f"OBSERVABLE_INCLUDE(0) {obs}")

    return stim.Circuit("\n".join(lines))
