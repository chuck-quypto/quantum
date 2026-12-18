import stim


def _count_error_mechanisms(dem: stim.DetectorErrorModel) -> int:
    total = 0
    for instruction in dem:
        if isinstance(instruction, stim.DemRepeatBlock):
            total += instruction.repeat_count * _count_error_mechanisms(instruction.body_copy())
        elif instruction.type == "error":
            total += 1
    return total


def solve() -> int:
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=15,
        rounds=15,
        after_clifford_depolarization=0.001,
        before_round_data_depolarization=0.001,
        before_measure_flip_probability=0.001,
        after_reset_flip_probability=0.001,
    )
    dem = c.detector_error_model(decompose_errors=False)
    return int(_count_error_mechanisms(dem))
