# GPU environment (Colab)

CUDA-Q and cuQuantum need Linux and an NVIDIA GPU, and their pins conflict with parts of the core environment, so they belong here and are built on Colab rather than locally.

State (15 December 2026): Colab is in use, but there is no reusable setup script yet. E6's NTU transformer fine-tuning ran on a Colab L4 through `experiments/e06-willow-finetune/colab_ntu_d7.ipynb` (5.90 compute units), driven headlessly with Google's Colab command-line tool from WSL on the owner's Windows machine. PyTorch comes preinstalled on Colab; the notebook installs what else it needs. CUDA-Q has not been installed or used yet.

Plan: a `setup.sh` that installs this repo's `qwb` package (and `cudaq` when an experiment needs it) into a Colab runtime, so every GPU experiment starts the same way. Shut runtimes down as soon as a job ends; compute units are charged while a runtime is up.
