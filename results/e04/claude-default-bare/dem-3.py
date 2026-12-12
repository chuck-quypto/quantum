import stim
import pymatching


def solve():
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=2,
        after_clifford_depolarization=0.001,
        before_round_data_depolarization=0.0001,
        before_measure_flip_probability=0.005,
        after_reset_flip_probability=0.002,
    )
    dem = c.detector_error_model(decompose_errors=True)
    m = pymatching.Matching.from_detector_error_model(dem)

    edges = 0
    boundary_edges = 0
    for u, v, _data in m.edges():
        if u is None or v is None:
            boundary_edges += 1
        else:
            edges += 1
    return (edges, boundary_edges)
