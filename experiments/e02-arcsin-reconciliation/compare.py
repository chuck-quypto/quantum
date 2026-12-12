"""E2: put the two arcsin results on one cost metric.

Numbers are transcribed from the papers (see README for table and row references).
Run: python compare.py            prints the comparison table
     python compare.py --t-per-toffoli 7   to see how the conversion choice moves it
"""
from __future__ import annotations

import argparse

# DeepMind, arXiv:2611.09822v2. Metric: qubits x T gates.
DM_BASELINE_QT = 1.08e8        # stated as a lower bound (">1.08e8") for the piecewise-polynomial baseline
DM_NEW_T, DM_NEW_QUBITS = 3698, 100

# Harvard / Anthropic / QuEra, arXiv:2610.22367v1. Metric: Toffoli count x peak qubits.
HV_BASELINE_TOF, HV_BASELINE_QUBITS = 1.6e4, 300
HV_NEW_TOF, HV_NEW_QUBITS = 1348, 115


def table(t_per_tof: float) -> list[tuple[str, float, float, float]]:
    """Rows of (label, T gates, qubits, qubits x T), everything converted to T gates."""
    rows = [
        ("Harvard baseline", HV_BASELINE_TOF * t_per_tof, HV_BASELINE_QUBITS),
        ("Harvard new", HV_NEW_TOF * t_per_tof, HV_NEW_QUBITS),
        ("DeepMind baseline (lower bound)", DM_BASELINE_QT / 1.0, None),
        ("DeepMind new", DM_NEW_T, DM_NEW_QUBITS),
    ]
    out = []
    for label, t, q in rows:
        out.append((label, t if q else float("nan"), q or float("nan"), t * q if q else t))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t-per-toffoli", type=float, default=4.0,
                    help="4 for a Toffoli built with a measured ancilla (Jones 2013), 7 for the textbook unitary circuit")
    k = ap.parse_args().t_per_toffoli
    rows = {r[0]: r for r in table(k)}
    print(f"T gates per Toffoli: {k:g}\n")
    print(f"{'':34s}{'T gates':>12s}{'qubits':>8s}{'qubits x T':>14s}")
    for label, t, q, qt in rows.values():
        ts = f"{t:12,.0f}" if t == t else f"{'not given':>12s}"
        qs = f"{q:8.0f}" if q == q else f"{'':>8s}"
        print(f"{label:34s}{ts}{qs}{qt:14.3g}")

    hv_b, hv_n = rows["Harvard baseline"][3], rows["Harvard new"][3]
    dm_b, dm_n = rows["DeepMind baseline (lower bound)"][3], rows["DeepMind new"][3]
    print()
    print(f"Harvard headline factor   {hv_b / hv_n:6.1f}   (paper prints 32)")
    print(f"DeepMind headline factor  {dm_b / dm_n:6.1f}   (paper prints >290)")
    print(f"Ratio of the two headlines            {(dm_b / dm_n) / (hv_b / hv_n):5.1f}")
    print(f"  from the baselines differing        {dm_b / hv_b:5.1f}   (DeepMind's starting point is this much costlier)")
    print(f"  from the new circuits differing     {hv_n / dm_n:5.1f}   (DeepMind's result is this much cheaper)")
    print(f"DeepMind new against Harvard baseline {hv_b / dm_n:5.1f}")
    print(f"Harvard new against DeepMind baseline {dm_b / hv_n:5.1f}")


if __name__ == "__main__":
    main()
