# GPU environment (Colab)

CUDA-Q and cuQuantum need Linux and an NVIDIA GPU, and their pins conflict with parts of the core environment, so they live here and are built on Colab rather than locally.

Not built yet. The first experiment that needs it is E5 at distance 5 and above (PyTorch on a T4 or L4, which Colab already provides) and later the CUDA-Q experiments. Plan: a `setup.sh` that installs `cudaq` and this repo's `qwb` package into the Colab runtime, driven from the workbench with the Colab command-line tool.
