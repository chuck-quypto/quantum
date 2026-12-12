# Security Policy

## Reporting a Vulnerability

If you discover a security issue in this repository, please report it privately via **GitHub Security Advisories** ("Report a vulnerability" in the Security tab) rather than opening a public issue.

## Trust Boundaries

This repository is a personal research workbench designed for local and single-user Colab execution. Please note the following explicit trust boundaries:

- **`qwb/sandbox.py` and `experiments/e03-agent-tooling-ab/run.py`:** Candidate code runs in a separate Python subprocess (`python -I`) with a stripped environment (excluding `QISKIT_IBM_TOKEN`, `QWB_ALLOW_QPU`, and other parent secrets) and a wall-clock timeout. This is **accident isolation** (against infinite loops, crashes, and accidental secret leakage), not a hardened multi-tenant sandbox against malicious code. Run untrusted search loops inside a container or ephemeral cloud VM.
- **`qwb/agents.py`:** Invokes local coding agent CLIs (`claude`, `gemini`) with host access. Only run it on repositories and prompts you trust.
- **External model checkpoints (`d7.pth`):** `experiments/e06-willow-finetune/finetune_ntu.py` loads an upstream Hugging Face checkpoint (`Dreamworldsmile/ntu-surface-code-decoder`, `surface/d7.pth`) using `torch.load(..., weights_only=False)`. Only load checkpoints from sources you trust. Our own training/resume checkpoints use `weights_only=True`.
- **Quantum hardware guard (`qwb/qpu.py`):** Real QPU submission is disabled by default and requires explicitly setting `QWB_ALLOW_QPU=1`. Never commit `.env` files, `QISKIT_IBM_TOKEN`, or IBM Cloud CRNs.
