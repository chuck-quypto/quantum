import numpy as np
import stim
import pymatching


def solve():
    dem = stim.DetectorErrorModel("""
error(0.1) D0 L0
error(0.1) D0 D1
error(0.05) D1 D2
error(0.2) D2 D3
error(0.1) D3
""")
    matching = pymatching.Matching.from_detector_error_model(dem)
    syndrome = np.zeros(matching.num_detectors, dtype=np.uint8)
    syndrome[1] = 1
    syndrome[3] = 1
    _, weight = matching.decode(syndrome, return_weight=True)
    return float(weight)


if __name__ == "__main__":
    print(solve())
