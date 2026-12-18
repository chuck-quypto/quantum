import re


def _run(lines, offset, errors):
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].strip()
        i += 1
        if not line or line.startswith("#"):
            continue
        if line.startswith("repeat"):
            count = int(line.split()[1])
            depth = 1
            body = []
            while i < n and depth > 0:
                l = lines[i]
                i += 1
                depth += l.count("{") - l.count("}")
                if depth > 0:
                    body.append(l)
            for _ in range(count):
                offset = _run(body, offset, errors)
        elif line.startswith("shift_detectors"):
            rest = re.sub(r"\([^)]*\)", "", line)
            offset += int(rest.split()[-1])
        elif line.startswith("error"):
            m = re.match(r"error\(([^)]*)\)(.*)", line)
            p = float(m.group(1))
            mask = 0
            for t in m.group(2).split():
                if t.startswith("D"):
                    mask ^= 1 << (offset + int(t[1:]))
                elif t.startswith("L"):
                    mask ^= 1 << (64 + int(t[1:]))
            errors.append((p, mask))
    return offset


def solve():
    errors = []
    _run(DEM_TEXT.splitlines(), 0, errors)
    dp = {0: 1.0}
    for p, mask in errors:
        new = {}
        for s, v in dp.items():
            new[s] = new.get(s, 0.0) + (1 - p) * v
            t = s ^ mask
            new[t] = new.get(t, 0.0) + p * v
        dp = new
    return float(dp.get(1 << 64, 0.0))
