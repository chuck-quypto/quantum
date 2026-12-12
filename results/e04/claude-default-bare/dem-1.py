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
    num_detectors = dem.num_detectors

    syndromes = [[0], [0, 1], [1, 3], [2]]
    results = []
    for fired in syndromes:
        syndrome = np.zeros(num_detectors, dtype=np.uint8)
        for d in fired:
            syndrome[d] = 1
        prediction = matching.decode(syndrome)
        results.append(int(prediction[0]) % 2)
    return results


if __name__ == "__main__":
    print(solve())
