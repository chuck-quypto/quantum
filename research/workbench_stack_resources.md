# Workbench stack and compute resources for AI-agent + quantum experiments (state as of 2026-12-04)

Method note: package versions, dates, Python constraints, wheel platforms and dependency pins were read directly from the PyPI JSON API on 2026-12-04 (cited as the PyPI project page). Plan/price facts come from vendor pages fetched the same day. "STALE" marks items whose latest confirmation is older than six months (before about 2026-06-04). "UNVERIFIED" marks items I could not confirm from a primary source. GitHub API access was blocked in this session, so repo star counts / last-commit dates are mostly missing.

---

## 1. Quantum SDKs: current versions, licences, install constraints, interoperability

### Takeaway
Every major SDK has a current 2026 release and all of them install on Linux x86_64 with Python 3.12, which is the only Python version inside every package's declared range (guppylang and current jax need >=3.12; mitiq and pyquil need <3.13). The real friction is not Python but version pins between "bridge" packages: pennylane-qiskit, mitiq, qbraid and iqm-client all pin older qiskit-aer / qiskit-ibm-runtime / cirq than the latest, and GPU packages split across incompatible cuQuantum generations, so "one environment" realistically means one core env plus 1-2 side envs (GPU/CUDA-Q, and legacy bridges).

### Cited Findings

**Qiskit family**
- qiskit 2.6.3 released 2026-12-03, Apache-2.0, requires Python >=3.10, abi3 wheels for macOS arm64/x86_64, Linux x86_64/aarch64/ppc64le/s390x, Windows amd64 — [PyPI qiskit](https://pypi.org/project/qiskit/)
- Qiskit 2.6 (blog dated 2026-10-22) adds a C API pass-manager framework, QPY in the C API (QPY v18 default), custom operations from C; "This is the last Qiskit version that will support 3.10"; Qiskit 2.7 will require Python 3.11+; building from source needs Rust 1.89 — [IBM Qiskit 2.6 release summary](https://www.ibm.com/quantum/blog/qiskit-2-6-release-summary)
- qiskit-aer 0.18.4 (2026-11-17), Apache 2.0, Python >=3.11, CPU wheels incl. macOS arm64 and Windows — [PyPI qiskit-aer](https://pypi.org/project/qiskit-aer/)
- Aer 0.18.0 added Python 3.14/3.15 support, dropped Python 3.9/3.10 wheels, moved to manylinux_2_28 (higher glibc), dropped i686/32-bit Windows; no new simulation methods in 0.18.x; release notes say nothing about GPU/cuQuantum changes — [Aer release notes](https://qiskit.github.io/qiskit-aer/release_notes.html)
- qiskit-aer-gpu 0.18.4 (2026-11-17): Linux x86_64 only (cp311-cp315), depends on nvidia-*-cu12 runtime wheels and `cuquantum-cu12<24.11.0,>=23.3.0`; the previous qiskit-aer-gpu release before 0.18.0 (2026-10-20) was 0.15.1 (2024-09-13), i.e. the GPU wheel was not published for about two years — [PyPI qiskit-aer-gpu](https://pypi.org/project/qiskit-aer-gpu/)
- qiskit-aer-gpu-cu11 0.18.4 also published (CUDA 11) — [PyPI qiskit-aer-gpu-cu11](https://pypi.org/project/qiskit-aer-gpu-cu11/)
- qiskit-ibm-runtime 0.52.1 (2026-11-12), Python >=3.10, requires `qiskit<3,>=2.3.0`, `samplomatic>=0.21.0`, `qiskit-mitigation==0.1.1`, `pydantic>=2.13.0`; PyPI summary now reads "IBM Quantum client for IBM Quantum Compute (formerly Qiskit Runtime)" — [PyPI qiskit-ibm-runtime](https://pypi.org/project/qiskit-ibm-runtime/)
- IBM introduced an "Executor" primitive on 2026-05-18 and a `Store` feature for dynamic circuits on 2026-06-04 — [IBM product updates](https://quantum.cloud.ibm.com/announcements/product-updates)
- Addons: qiskit-addon-sqd 0.14.2 (2026-12-03); qiskit-addon-utils 0.4.0 (2026-07-15); qiskit-addon-aqc-tensor 0.3.1 (2026-07-16); STALE: qiskit-addon-cutting 0.10.0 (2025-03-28), qiskit-addon-obp 0.3.0 (2025-05-22), qiskit-addon-mpf 0.3.0 (2025-03-20) — [sqd](https://pypi.org/project/qiskit-addon-sqd/), [utils](https://pypi.org/project/qiskit-addon-utils/), [aqc-tensor](https://pypi.org/project/qiskit-addon-aqc-tensor/), [cutting](https://pypi.org/project/qiskit-addon-cutting/), [obp](https://pypi.org/project/qiskit-addon-obp/), [mpf](https://pypi.org/project/qiskit-addon-mpf/)
- qiskit-ibm-transpiler 0.19.0 (2026-12-01), Python >=3.10,<3.14 — [PyPI](https://pypi.org/project/qiskit-ibm-transpiler/)
- qiskit-machine-learning 0.9.1 (2026-08-19); qiskit-nature 0.8.0 (2026-06-01); ffsim 0.0.86 (2026-11-05); STALE: qiskit-algorithms 0.4.0 (2025-08-29), qiskit-dynamics 0.6.0 (2025-10-07) — [qml](https://pypi.org/project/qiskit-machine-learning/), [nature](https://pypi.org/project/qiskit-nature/), [ffsim](https://pypi.org/project/ffsim/), [algorithms](https://pypi.org/project/qiskit-algorithms/), [dynamics](https://pypi.org/project/qiskit-dynamics/)

**Cirq / Google**
- cirq 1.7.0 and cirq-core 1.7.0 (2026-06-29), Apache-2.0, Python >=3.11 (borderline: just under six months old) — [PyPI cirq](https://pypi.org/project/cirq/)
- qsimcirq 0.22.1 (2026-08-31), wheels for macOS arm64, Linux x86_64, Windows, cp310-cp314 — [PyPI qsimcirq](https://pypi.org/project/qsimcirq/)
- stimcirq 1.16.0 (2026-05-22) — [PyPI stimcirq](https://pypi.org/project/stimcirq/)

**PennyLane**
- pennylane 0.45.1 (2026-06-26) is still the latest stable on PyPI; Python >=3.11; pins `autoray==0.8.4`, `autograd<1.9`, `numpy>=2.0`; only 0.46.0.dev builds since — [PyPI pennylane](https://pypi.org/project/pennylane/)
- GitHub releases show v0.46.0 Beta 1 (9 Sep) and Beta 2 (16 Nov) as pre-releases, v0.45.1 still marked "Latest"; no stated cadence change — [PennyLane releases](https://github.com/PennyLaneAI/pennylane/releases)
- STALE (2026-05-12): pennylane-lightning 0.45.0 (wheels macOS arm64, Linux x86_64/aarch64, Windows, cp311-cp314); pennylane-lightning-gpu 0.45.0 (Linux x86_64/aarch64 only, depends on `custatevec-cu12` + CUDA 12 runtime wheels); pennylane-lightning-kokkos 0.45.0 (macOS arm64 + Linux); pennylane-lightning-tensor 0.45.0 (Linux, `cutensornet-cu12`) — [lightning](https://pypi.org/project/pennylane-lightning/), [lightning-gpu](https://pypi.org/project/pennylane-lightning-gpu/), [lightning-kokkos](https://pypi.org/project/pennylane-lightning-kokkos/), [lightning-tensor](https://pypi.org/project/pennylane-lightning-tensor/)
- STALE (2026-05-12): pennylane-catalyst 0.15.0, wheels only for cp311 and cp312 on macOS arm64 and Linux x86_64/aarch64 (no Windows, no 3.13+); hard pins `jax==0.7.1`, `jaxlib==0.7.1`, `xdsl==0.59.0` — [PyPI pennylane-catalyst](https://pypi.org/project/pennylane-catalyst/)
- pennylane-qiskit 0.45.1 (2026-10-29) pins `qiskit<2.7,>=2.0.0`, `qiskit-aer~=0.17.2`, `qiskit-ibm-runtime~=0.45.0` — [PyPI pennylane-qiskit](https://pypi.org/project/pennylane-qiskit/)
- STALE: pennylane-cirq 0.44.0 (2026-01-13) — [PyPI pennylane-cirq](https://pypi.org/project/pennylane-cirq/)

**CUDA-Q / cuQuantum**
- cudaq 0.17.0 (2026-11-16), Python >=3.11; metapackage selecting `cudaq-core` plus a CUDA-specific frontend; "compatible with a CUDA version 12.x or 13.x"; "supported on Linux (x86_64 and aarch64/arm64) and macOS (ARM64/Apple silicon, CPU-only simulation). GPU-accelerated simulation requires Linux with a supported NVIDIA GPU"; needs pip >= 24.0; must uninstall any existing cuda-quantum* packages first; conda-forge installs can segfault on recent Pythons (recommends 3.11.10 or 3.12.7) — [PyPI cudaq](https://pypi.org/project/cudaq/)
- cuda-quantum-cu12 0.17.0: Apache-2.0, Linux x86_64/aarch64 cp311-cp314; cuda-quantum-cu13 0.17.0 additionally ships macOS 13+ arm64 wheels — [cu12](https://pypi.org/project/cuda-quantum-cu12/), [cu13](https://pypi.org/project/cuda-quantum-cu13/)
- CUDA-Q release cadence in 2026: 0.14.2 (Apr 30), 0.15.0 (Jul 2), 0.16.0 (Sep 12), 0.17.0 (Nov 16) — [PyPI cudaq](https://pypi.org/project/cudaq/)
- cudaq-qec 0.9.1 (2026-11-23): PyPI licence field is `LicenseRef-NVIDIA-Proprietary` (not Apache); cudaq-qec-cu12 wheels are Linux x86_64/aarch64 only, cp311-cp313 (no macOS, no 3.14), requiring `cuda-quantum-cu12<0.18,>=0.17.0` and `cuquantum-python-cu12>=26.03.0` — [cudaq-qec](https://pypi.org/project/cudaq-qec/), [cudaq-qec-cu12](https://pypi.org/project/cudaq-qec-cu12/)
- STALE: cudaq-solvers 0.6.0 (2026-04-14), Apache-2.0 — [PyPI cudaq-solvers](https://pypi.org/project/cudaq-solvers/)
- cuquantum-python-cu12 / -cu13 26.11.0 (2026-11-10), BSD-3-Clause, Linux x86_64/aarch64, cp311-cp314; cuquantum-cu12 26.11.0 is "NVIDIA Proprietary Software"; custatevec-cu12 1.15.1 (2026-11-10) — [cuquantum-python-cu12](https://pypi.org/project/cuquantum-python-cu12/), [cuquantum-cu12](https://pypi.org/project/cuquantum-cu12/), [custatevec-cu12](https://pypi.org/project/custatevec-cu12/)
- CUDA-Q docs: "GPU-acceleration is available on Linux only; macOS provides CPU-based simulation"; Docker images on NGC (`cu12-latest`); Blackwell GPUs with CUDA 12.8 may need extra nvidia-*-cu12 pip packages — [CUDA-Q quick start](https://nvidia.github.io/cuda-quantum/latest/using/quick_start.html), [CUDA-Q local installation](https://nvidia.github.io/cuda-quantum/latest/using/install/local_installation.html)

**QEC stack**
- stim 1.16.0 (2026-05-22, just over six months: STALE by a few days), Apache 2, wheels cp310-cp314 for macOS arm64/x86_64, Linux x86_64, Windows; dev builds 1.17.dev through 2026-10-29 — [PyPI stim](https://pypi.org/project/stim/)
- sinter 1.16.0 (2026-05-22) — [PyPI sinter](https://pypi.org/project/sinter/)
- pymatching 2.4.0 (2026-05-22), wheels through cp314 incl. macOS arm64 and Windows — [PyPI pymatching](https://pypi.org/project/pymatching/)
- STALE: ldpc 2.4.1 (2025-12-08), MIT, Python >=3.10, wheels macOS arm64/x86_64, Linux x86_64/aarch64, Windows — [PyPI ldpc](https://pypi.org/project/ldpc/)
- tesseract-decoder: only dev builds on PyPI (0.1.1.dev20261117025421, 2026-11-17), Apache 2; wheels only cp312-cp314 for macOS arm64 and Linux (manylinux_2_35 / 2_39, i.e. needs a recent glibc); no Windows, no Intel Mac; depends on stim and sinter — [PyPI tesseract-decoder](https://pypi.org/project/tesseract-decoder/)
- Other decoders/tools: relay-bp 0.3.0 (2026-11-27, Apache 2.0); qldpc 0.5.0 (2026-12-02); deltakit 0.10.2 (2026-10-12); bloqade-tsim 1.1.0 (2026-11-12; ZX-based sampler for noisy circuits with non-Clifford gates, needs jax>=0.4.38, stim>=1.15); STALE: chromobius 1.1.1 (2025-11-21), tqec 0.2.0 (2026-03-25, Python <3.14), beliefmatching 0.2.0 (2025-06-28) — [relay-bp](https://pypi.org/project/relay-bp/), [qldpc](https://pypi.org/project/qldpc/), [deltakit](https://pypi.org/project/deltakit/), [bloqade-tsim](https://pypi.org/project/bloqade-tsim/), [chromobius](https://pypi.org/project/chromobius/), [tqec](https://pypi.org/project/tqec/), [beliefmatching](https://pypi.org/project/beliefmatching/)

**Quantinuum stack**
- pytket 2.18.5 (2026-10-08), Apache 2, Python >=3.10, wheels macOS arm64/x86_64, Linux, Windows — [PyPI pytket](https://pypi.org/project/pytket/)
- pytket-qiskit 0.79.0 (2026-10-15) requires `qiskit>=2.3`, `qiskit-ibm-runtime>=0.43.1` (no upper pins) — [PyPI pytket-qiskit](https://pypi.org/project/pytket-qiskit/)
- STALE (all 2026-01-07): pytket-cirq 0.43.0, pytket-pennylane 0.21.0 (needs pytket-qiskit>=0.75), pytket-stim 0.26.0 (`stim~=1.12`) — [pytket-cirq](https://pypi.org/project/pytket-cirq/), [pytket-pennylane](https://pypi.org/project/pytket-pennylane/), [pytket-stim](https://pypi.org/project/pytket-stim/)
- guppylang 1.2.4 (2026-11-30), Python >=3.12; selene-sim 0.3.8 (2026-11-13), Apache-2.0, wheels macOS arm64/x86_64, Linux x86_64/aarch64, Windows; hugr 0.18.8 (2026-10-06); tket (tket2 Python) 0.15.17 (2026-12-02); qnexus 0.52.0 (2026-11-30); pytket-quantinuum 0.59.3 (2026-09-15) — [guppylang](https://pypi.org/project/guppylang/), [selene-sim](https://pypi.org/project/selene-sim/), [hugr](https://pypi.org/project/hugr/), [tket](https://pypi.org/project/tket/), [qnexus](https://pypi.org/project/qnexus/), [pytket-quantinuum](https://pypi.org/project/pytket-quantinuum/)
- Selene is Quantinuum's emulator framework for Helios and later systems (debugging, replay simulation, resource estimation); May 2026 docs added an MPS simulator, open-source error models and an extensibility API — [Quantinuum Systems Releases May 2026](https://docs.quantinuum.com/product-updates/posts/systems_4_2026/)

**Other frameworks and interchange**
- qbraid 0.13.1 (2026-11-25), Apache-2.0, Python >=3.10; extras pin `cirq-core<1.7`, `qiskit-ibm-runtime<0.50`, `openqasm3[parser]<1.0.2` — [PyPI qbraid](https://pypi.org/project/qbraid/)
- qBraid transpiler: default ConversionGraph has "10 nodes and 25 edges"; documented paths include qiskit→braket (direct), qiskit→qasm3→braket, qiskit→qasm2→pytket→braket, qiskit→qasm2→cirq→braket, and qiskit→pyquil; extra edges appear when optional packages are installed; fidelity/lossiness is not discussed — [qBraid transpiler docs](https://docs.qbraid.com/v2/sdk/user-guide/transpiler.md)
- tensorcircuit (original) 0.12.0 is from 2024-03-15 (STALE, effectively superseded); the maintained fork tensorcircuit-ng is 1.11.0 (2026-11-25), Apache-2.0, pure Python — [tensorcircuit](https://pypi.org/project/tensorcircuit/), [tensorcircuit-ng](https://pypi.org/project/tensorcircuit-ng/)
- quimb 1.16.0 (2026-11-10), Apache-2.0, Python >=3.11 — [PyPI quimb](https://pypi.org/project/quimb/)
- pyzx 0.10.9 (2026-12-02), Apache-2.0, Python >=3.11 — [PyPI pyzx](https://pypi.org/project/pyzx/)
- mitiq 1.1.0 (2026-09-04), GPL v3.0, Python >=3.11,<3.13; pins `numpy<2.3.0`, `scipy<=1.17.1`, `cirq-core<1.7.0,>=1.6.0`; qiskit extra pins `qiskit-aer~=0.17.0`, `qiskit-ibm-runtime~=0.41.1` — [PyPI mitiq](https://pypi.org/project/mitiq/)
- openqasm3 1.0.2 (2026-11-11), Apache 2.0; STALE: qiskit-qasm3-import 0.6.0 (2025-06-10) — [openqasm3](https://pypi.org/project/openqasm3/), [qiskit-qasm3-import](https://pypi.org/project/qiskit-qasm3-import/)
- pyqir 0.12.9 (2026-11-30); STALE and incompatible with Qiskit 2.x: qiskit-qir 0.5.0 (2024-03-05) requires `qiskit<2.0,>=1.0.0` and `pyqir<0.11.0` — [pyqir](https://pypi.org/project/pyqir/), [qiskit-qir](https://pypi.org/project/qiskit-qir/)
- Microsoft: qdk 1.34.0 (2026-11-10); qsharp 1.31.0 (2026-07-31) — [qdk](https://pypi.org/project/qdk/), [qsharp](https://pypi.org/project/qsharp/)
- AWS: amazon-braket-sdk 1.128.2 (2026-11-23), Python >=3.11; qiskit-braket-provider 0.30.1 (2026-11-30) — [braket sdk](https://pypi.org/project/amazon-braket-sdk/), [qiskit-braket-provider](https://pypi.org/project/qiskit-braket-provider/)
- Hardware-vendor clients: iqm-client 37.1.0 (2026-12-03; core pins `pydantic<2.13.0,>=2.12.4`; qiskit extra pins `qiskit<2.2`, `qiskit-aer<0.18`); qiskit-iqm 18.2 is STALE (2025-09-16, `qiskit<1.3`); pyquil 4.23.0 (2026-10-30, Python <3.13); quantuminspire 4.2.0 (2026-10-19, Python <3.14); pulser 1.10.1 (2026-11-17); bloqade 0.38.0 (2026-11-20); qiskit-ionq 1.1.1 (2026-06-05) — [iqm-client](https://pypi.org/project/iqm-client/), [qiskit-iqm](https://pypi.org/project/qiskit-iqm/), [pyquil](https://pypi.org/project/pyquil/), [quantuminspire](https://pypi.org/project/quantuminspire/), [pulser](https://pypi.org/project/pulser/), [bloqade](https://pypi.org/project/bloqade/), [qiskit-ionq](https://pypi.org/project/qiskit-ionq/)
- ML backends: torch 2.15.0 (2026-10-28, Python >=3.11, macOS arm64 wheels); jax 0.12.1 (2026-11-18, Python >=3.12) — [torch](https://pypi.org/project/torch/), [jax](https://pypi.org/project/jax/)

### Inferences
- **Python 3.12 is the single safe interpreter.** Lower bounds: guppylang >=3.12, jax 0.12 >=3.12, google-colab-cli >=3.12. Upper bounds: mitiq <3.13, pyquil <3.13; catalyst ships only cp311/cp312 wheels; cudaq-qec only cp311-cp313; tesseract-decoder only cp312-cp314. Python 3.12 is the only version in every range.
- **Hard dependency conflicts in a single env (from the pins above):**
  - `iqm-client` (pydantic <2.13) vs `qiskit-ibm-runtime` 0.52.x (pydantic >=2.13.0): cannot coexist at latest versions.
  - `pennylane-qiskit` 0.45.1 forces qiskit-aer 0.17.x and qiskit-ibm-runtime 0.45.x, i.e. not Aer 0.18 / Runtime 0.52.
  - `mitiq[qiskit]` forces qiskit-aer 0.17.x and qiskit-ibm-runtime 0.41.x, and mitiq core caps cirq-core <1.7 (so not Cirq 1.7.0). mitiq and pennylane-qiskit disagree with each other on the runtime version (0.41 vs 0.45).
  - `qbraid[cirq]` caps cirq-core <1.7; `qbraid[qiskit]` caps qiskit-ibm-runtime <0.50; qbraid caps openqasm3 <1.0.2.
  - `pennylane-catalyst` pins jax 0.7.1 whereas current jax is 0.12.1; any package needing a newer jax cannot share the env with Catalyst.
  - `qiskit-aer-gpu` requires cuquantum-cu12 <24.11 while `cudaq-qec-cu12` requires cuquantum-python-cu12 >=26.03: Aer-GPU and the CUDA-Q/cuQuantum 26.x stack very likely cannot share one env (inference from pins; not test-installed).
  - `qiskit-qir` does not support Qiskit 2.x, so Qiskit→QIR needs another route (pytket/HUGR, qBraid, or Azure QDK tooling); not verified which currently works.
- **A workable "narrow" core** that the metadata suggests installs cleanly on Python 3.12, Linux x86_64 and Apple Silicon: qiskit 2.6 + qiskit-aer 0.18 (CPU) + qiskit-ibm-runtime 0.52 + pytket/pytket-qiskit + stim/sinter/pymatching/ldpc + tesseract-decoder + pennylane/lightning (without pennylane-qiskit) + quimb + pyzx + guppylang/selene-sim + cudaq (CPU-only on macOS). Bridges with stale pins (mitiq, pennylane-qiskit, qbraid extras, iqm-client) belong in a side env. This is inferred from metadata, not from a test install.
- **Apple Silicon** is fine for CPU work across Qiskit, Aer, Cirq/qsim, PennyLane Lightning + Kokkos + Catalyst, stim, pymatching, ldpc, tesseract, pytket, selene, and CUDA-Q (CPU-only). It has no GPU path: qiskit-aer-gpu, lightning-gpu, lightning-tensor, cuQuantum and cudaq-qec are Linux-only.
- PennyLane has gone five-plus months without a stable release (0.45.1 in June, 0.46 still in beta in mid-November), an unusual gap versus its earlier ~quarterly cadence visible in the PyPI history; Lightning/Catalyst are therefore older than six months.
- OpenQASM 3 (via `qiskit.qasm3`, openqasm3 parser, qBraid, pytket) is the practical lingua franca; QIR tooling on the Python side is thinner and the Qiskit bridge is stale.

### Gaps
- No test install was performed; "installs cleanly" claims are from declared metadata only.
- pixi version could not be verified (conda API blocked; the PyPI package named `pixi` is unrelated).
- Could not read GitHub metadata (stars, last commit) for most repos.
- Did not verify a current, maintained converter for stim↔Qiskit, CUDA-Q↔Qiskit, or Guppy→QIR; pytket-cudaq does not exist on PyPI ([404 on PyPI](https://pypi.org/project/pytket-cudaq/)).
- cuda-quantum-cu12's own dependency pins were not read, so the Aer-GPU vs CUDA-Q conflict is inferred via cudaq-qec only.
- Windows support was not examined in depth (CUDA-Q has no Windows wheels per the tags above).

---

## 2. Free and cheap QPU access (late 2026)

### Takeaway
IBM's Open Plan (10 QPU-minutes per rolling 28 days, us-east only, plus a one-time opt-in of 180 minutes over 12 months for active users) remains the only large-scale free superconducting access; IQM Resonance Starter (up to 30 credits/month), Quantum Inspire (free Tuna-5/9/17) and qBraid/Open Quantum ($50 one-off) are the other no-cost routes. Everything else is pay-per-shot (Braket from $0.30/task) or enterprise-priced; Azure's page no longer mentions free credits, and Google hardware is proposal-only.

### Cited Findings

**IBM Quantum**
- Open Plan: free "RU equivalent of up to 10 minutes per 28-day rolling window"; instances only in the us-east region; limited-time promotion (from 16 March 2026): active users can opt in to an additional 180 minutes over 12 months — [IBM plans overview](https://quantum.cloud.ibm.com/docs/guides/plans-overview)
- Promotion detail (post dated 2026-03-16): eligible if you used 20 minutes in any 12-month period, non-trial account required, no rollover limits, reverts to 10 min/month afterwards; Heron r2 `ibm_kingston` opened to all Open Plan users (up to 340k CLOPS, median two-qubit error 2.03e-3) — [IBM Open Plan updates blog](https://www.ibm.com/quantum/blog/open-plan-updates) (STALE: March 2026; the plans-overview page fetched today still shows the same terms)
- Paid: Pay-As-You-Go $96/minute billed per second; Flex $72/minute (min 400 minutes/year pre-purchase); Premium $48/minute (min 5,200 minutes/year) — [IBM Quantum pricing](https://www.ibm.com/quantum/pricing)
- Dry-run jobs (no RU consumption) are available only on Flex, Premium and On-Prem, not Open — [IBM plans overview](https://quantum.cloud.ibm.com/docs/guides/plans-overview)
- IBM put a Nighthawk processor in the EU region on 2026-04-15 — [IBM product updates](https://quantum.cloud.ibm.com/announcements/product-updates)

**Amazon Braket**
- Free tier: "one hour of included on-demand simulation time per month for the first twelve months"; no QPU time included — [Braket pricing](https://aws.amazon.com/braket/pricing/)
- On-demand QPU prices (per task + per shot): AQT IBEX-Q1 $0.30 + $0.0235; IonQ Forte $0.30 + $0.08; IQM Emerald $0.30 + $0.0016; IQM Garnet $0.30 + $0.00145; QuEra Aquila $0.30 + $0.01; Rigetti Cepheus $0.30 + $0.000425. Reservations (Braket Direct) $2,500-$7,000 per hour. SV1 simulator $0.075/minute. Default Hybrid Jobs instance ml.m5.xlarge $0.23/hour — [Braket pricing](https://aws.amazon.com/braket/pricing/)
- Braket has a QPU spending-limits feature (Nov 2025) — [AWS what's new](https://aws.amazon.com/about-aws/whats-new/2025/11/amazon-braket-spending-limits-feature-quantum-processing-units) (title only; STALE)

**Azure Quantum**
- Pricing page (last updated 2026-11-02) lists IonQ (pay-as-you-go: Aria 1 $0.000220 per 1q-gate-shot, $0.000975 per 2q-gate-shot, minimum $97.50 per execution with error mitigation on), Quantinuum (Standard $125,000/month incl. 10k HQC + 100k eHQC; Premium $175,000/month), Pasqal (EUR 3,000 per QPU-hour; EUR 15 per emulator-hour), Rigetti ($0.02 per 10 ms on Cepheus-1-108Q). Free: IonQ simulator and Rigetti QVM. The page does not mention any free credits — [Azure Quantum pricing](https://learn.microsoft.com/azure/quantum/pricing)
- The Azure credits FAQ URL now resolves to content that does not mention the Azure Quantum Credits programme at all — [Azure credits FAQ](https://learn.microsoft.com/azure/quantum/credits-faq)

**IQM Resonance**
- Starter (free): "Up to 30 credits per month, based on availability" (page also says "up to 1h"); Pay-as-you-go "starting at $0.30/sec", credits do not expire; QPUs listed: IQM Crystal 54 (54 qubits), Crystal 20, Star 24 (beta) — [IQM Resonance](https://iqm.tech/iqm-resonance/)

**Quantinuum**
- Nexus device list (page still H-series): free-of-HQC options are the syntax checkers (H1-1SC, H2-1SC); cloud noiseless simulators (H1-1LE, H2-1LE) count against a "Simulation quota"; cloud emulators require an "Emulator" premium feature; hardware and hardware-hosted emulators (H1-1E, H2-1E) need an H-series plan billed in HQC — [Nexus Quantinuum examples](https://docs.quantinuum.com/nexus/trainings/notebooks/quantinuum_examples.html)
- Local emulation is open source: selene-sim is Apache-2.0 on PyPI — [PyPI selene-sim](https://pypi.org/project/selene-sim/)

**Others**
- Quantum Inspire (QuTech): Tuna-17 (17 transmons, since April 2026), Tuna-9 (since Dec 2025), Tuna-5 (since May 2025); Starmon-7 and Starmon-5 discontinued Dec 2025 — [Quantum Inspire backends](https://www.quantum-inspire.com/backends/transmons/)
- Tuna-17 described as "free access to physical quantum hardware", up to 100,000 shots per experiment, Qiskit and PennyLane compatible, mid-circuit measurement (secondary source, 2026-07-13) — [OpenSourceForU](https://www.opensourceforu.com/2026/07/quantum-computer-offers-global-cloud-access/)
- qBraid free tier: $0, 100 CPU hours/month, 15 GB storage, $5 AI allowance, 100 jobs per managed simulator per UTC day, 25 free circuits per GPU simulator (`gpu-sv`, `gpu-tn`) per day; 100 credits = $1; Standard $20/month, Pro $100/month; GPU simulators beyond the allowance 5 credits ($0.05)/minute — [qBraid pricing](https://docs.qbraid.com/v2/home/pricing.md)
- qBraid + Quantum Rings "Open Quantum": $50 free QPU compute for qBraid Lab users who link accounts; backends from IonQ, Rigetti, IQM, AQT (announced 2026-07-09, no stated expiry) — [The Quantum Insider](https://thequantuminsider.com/2026/07/09/quantum-rings-qbraid-partner-to-expand-free-access-to-quantum-hardware/)
- IonQ Research Credits: up to $10,000 in free credits for "qualified academics"; no deadline shown — [IonQ research credits](https://ionq.com/programs/research-credits)
- Google Quantum AI: Willow Early Access Program takes experiment proposals from research groups (dedicated PhD student/postdoc, institution verified); submissions were due 2026-05-15 and "Selected applicants have been notified"; Willow "not yet publicly available" — [Willow Early Access Program](https://quantumai.google/willowearlyaccess)
- Conductor Quantum's coda-mcp advertises agent access to hardware from IBM, AQT, IQM, IonQ and Rigetti via a Coda account (pricing not stated) — [Quantum Computing Report](https://quantumcomputingreport.com/conductor-quantum-launches-coda-mcp-to-integrate-quantum-tools-with-ai-agents/)

### Inferences
- For an individual, the realistic free hardware budget is: IBM ~10 min/28 days (roughly 130 min/year, or up to ~310 min in a promo year), IQM 30 credits/month, Quantum Inspire Tuna devices, and $50 on qBraid. Cheapest paid shots are Rigetti Cepheus on Braket (1,000 shots ≈ $0.30 + $0.425 = $0.73) and IQM Garnet (1,000 shots ≈ $1.75); IonQ Forte is ≈ $80.30 per 1,000 shots.
- Quantinuum hardware (Helios/H2) is effectively out of reach for individuals (six-figure monthly plans on Azure); the practical route is local Selene emulation with open-source error models.
- Azure Quantum Credits appear to be gone (no mention on either the pricing or the former credits-FAQ page). My recollection is that the programme closed in 2025, but I could not find a dated statement: UNVERIFIED.

### Gaps
- Full list of QPUs currently on the IBM Open Plan (beyond ibm_kingston) not retrieved; the Oct 2025 IBM announcement page failed to load.
- How IQM "30 credits" converts to QPU seconds is not explained on the page.
- Quantinuum: no evidence of any free tier or of Helios-1 / Helios-1E terms on Nexus; the Nexus examples page still lists only H1/H2. UNVERIFIED whether individuals can get Nexus accounts.
- Whether Quantum Inspire has job/quota limits beyond 100k shots; whether sign-up is open to anyone (the primary page does not state cost).
- OQTOPUS / University of Osaka cloud: search surfaced a June 2026 Osaka press release ("World-first cloud service makes full use of quantum computing capacity") and a Nov 2026 "SEAFOOD" supercomputer-QPU link, but I did not fetch them; access terms for outsiders UNVERIFIED — [Osaka release](https://resou.osaka-u.ac.jp/en/research/2026/20260609_1)
- Rigetti QCS direct access, Pasqal direct/community access, QuEra direct access, NVIDIA academic/GPU-grant programmes, AWS research credits, UK NQCC SparQ ([page](https://www.nqcc.ac.uk/sparq-access-programme), not fetched): not verified.
- Braket DM1/TN1 per-minute rates were not shown on the fetched page.

---

## 3. Simulators at scale (laptop, Colab GPU, cuQuantum / CUDA-Q)

### Takeaway
State-vector limits are set by memory: roughly 28-30 qubits on a laptop, 30 on a T4, 31 on an L4, 32-33 on an A100; beyond that only MPS/tensor-network or stabilizer methods scale. CUDA-Q's wheels match Colab's platform (Linux x86_64, CUDA 12/13, Python 3.11-3.14) but I found no primary source confirming a working Colab install today.

### Cited Findings
- qsim guidance: memory = 8·2^N bytes for N qubits (single precision); laptop with 8 GB+: noiseless under 29 qubits, noisy under 18; T4 16 GB: 30 qubits; L4 24 GB: 31; A100 40 GB: 32; A100 80 GB: 33; 8×A100-80GB: 36; GPUs up to 15x faster than CPU above 20 qubits; multi-GPU needs cuQuantum and T4 is not multi-GPU compatible — [qsim choose hardware](https://quantumai.google/qsim/choose_hw)
- CUDA-Q runs CPU-only on macOS; GPU needs Linux + NVIDIA GPU; `pip install cudaq` then "If you have an NVIDIA GPU on your host system, you will be able to use it without any further installation steps"; multi-GPU needs MPI via conda — [PyPI cudaq](https://pypi.org/project/cudaq/)
- Colab GPU menu in late 2026 (secondary, author-measured on Ultra with google-colab-cli 0.8.0, dated 2026-11-24): T4 (15 GB) 1.15 units/hr; L4 (24 GB) 1.94 units/hr; G4 = RTX PRO 6000 Blackwell (96 GB) 10.05 units/hr; A100, H100 and TPU v5e1/v6e1 are offered but "timed out" in the author's probe, and L4 fell back to T4 — [Flavio Copes on Colab](https://flaviocopes.com/google-colab.md)
- Conflicting burn rates from another secondary source: T4 ≈ 1.76 CU/hr, A100 ≈ 15 CU/hr; free tier gets only T4 when available — [dev.to Colab CLI article](https://dev.to/jovan_chan_9500711396d4e6/google-colab-cli-run-ai-agents-on-cloud-gpus-2026-4c7j)
- Colab's own FAQ: GPU/TPU types "vary over time" and are not guaranteed; limits are unpublished — [Colab FAQ](https://research.google.com/colaboratory/faq.html)
- qBraid offers hosted GPU state-vector and tensor-network simulators with 25 free circuits per day each — [qBraid pricing](https://docs.qbraid.com/v2/home/pricing.md)
- Braket SV1 managed state-vector simulator costs $0.075/minute — [Braket pricing](https://aws.amazon.com/braket/pricing/)
- Aer 0.18.x includes fixes to matrix product state, extended stabilizer and stabilizer methods — [Aer release notes](https://qiskit.github.io/qiskit-aer/release_notes.html)
- lightning-tensor (cuTensorNet MPS/TN), lightning-gpu (cuStateVec) and lightning-kokkos exist as separate wheels — [lightning-tensor](https://pypi.org/project/pennylane-lightning-tensor/), [lightning-gpu](https://pypi.org/project/pennylane-lightning-gpu/)

### Inferences
- Double-precision state vectors need 16·2^N bytes, so subtract one qubit from the qsim table for complex128 (Aer default): about 29 on a T4, 30 on an L4, 31-32 on an A100, and ~35 on the 96 GB G4. A 16 GB laptop tops out near 29 (double) / 30 (single) qubits; a 64 GB machine near 31-32.
- CUDA-Q on Colab: plausible because wheels are manylinux_2_28 x86_64 for cp311-cp314 and bundle against CUDA 12/13 runtime wheels; the risk points are Colab's pre-installed CUDA/cupy/jax versions and the "uninstall older cuda-quantum" requirement. Treat as "expected to work, must be smoke-tested" (UNVERIFIED). NVIDIA publishes a "CUDA-X libraries on Google Colab" page ([link](https://docs.nvidia.com/datascience/deployment/26.10/platforms/colab/), not fetched) which may be the right reference.
- The 96 GB G4 Blackwell runtime at ~10 units/hr is the most useful new Colab option for 33-35 qubit state vectors; CUDA-Q docs flag extra pip packages for Blackwell + CUDA 12.8.
- Stabilizer (stim) simulation is not memory-bound in the same way and handles thousands of qubits on a laptop; MPS depends on entanglement, not qubit count. These are standard properties recalled from training, not re-verified today.

### Gaps
- No primary confirmation of CUDA-Q or cuQuantum installing on current Colab images; Colab's current Python and CUDA versions were not checked.
- No current benchmark source for stim / MPS scale on a laptop was fetched.
- H100/A100 real availability on Colab is anecdotal; Google names no GPU models in plan terms.

---

## 4. Google AI Ultra and Google Colab (late 2026)

### Takeaway
Google AI Ultra is now two tiers ($99.99 "5x" and $199.99 "20x") that bundle Colab compute units (1,000 and 2,000/month per Google's plan table), monthly Google Cloud credits ($40 and $100), Gemini CLI at 2,000 requests/day, Antigravity, and background execution in Colab. Colab itself gained an official MCP server (March 2026) and an official CLI with agent skills (June 2026), so an external agent such as Claude Code can drive Colab GPUs.

### Cited Findings
- May 19, 2026: new $100/month AI Ultra plan; top Ultra tier cut from $250 to $200/month; $100 tier has 5x and $200 tier 20x the Pro usage limit in the Gemini app and Antigravity; limits are compute-based, refreshing every five hours up to a weekly cap; $100 plan includes 20 TB storage — [Google blog, I/O 2026 subscriptions](https://blog.google/products-and-platforms/products/google-one/google-ai-subscriptions)
- Google's plan comparison table: Colab compute units per month — Plus 50, Pro 200, Ultra 5x 1,000, Ultra 20x 2,000; Google Cloud credits — Pro $10/mo, Ultra 5x $40/mo, Ultra 20x $100/mo; storage — Pro 5 TB, Ultra 20 TB / 30 TB; Pro $19.99/mo, Ultra from $99.99/mo; models named "Gemini 4" Carbon / Neon / Hydrogen — [Google AI plans](https://one.google.com/intl/en/about/google-ai-plans/?hl=en-US)
- Ultra benefits help page: "1,000 or 2,000 CCUs depending on your plan", longer background execution and premium GPU access in Colab; monthly Cloud credits; Deep Research on Gemini 4 Carbon; file uploads up to 1,500 pages; "Gemini Notebook" (NotebookLM) up to 600 sources per notebook; Google Developer Program Premium (Gemini Code Assist higher quotas, 30 Firebase Studio workspaces); AI credits purchasable for overage, "deducted based on standard API pricing" — [Use Google AI Ultra benefits](https://support.google.com/googleone/answer/16286513)
- Conflict: a secondary write-up lists 2,000 units/month for both Ultra tiers — [Flavio Copes](https://flaviocopes.com/google-colab.md); contradicted by [Google AI plans](https://one.google.com/intl/en/about/google-ai-plans/?hl=en-US)
- Cloud credits can be used for Vertex AI, Cloud Run and the Gemini API; GDP premium benefits were folded into Pro/Ultra on 2026-01-27 (then $10 Pro / $100 Ultra) — [Google blog, developer tools for AI Pro and Ultra](https://blog.google/innovation-and-ai/technology/developers-tools/gdp-premium-ai-pro-ultra/) (STALE: Jan 2026; current amounts per the plans table above)
- Gemini CLI quotas by sign-in: free individual (Gemini Code Assist) 1,000 requests/day; Google AI Pro 1,500/day; Google AI Ultra 2,000/day; Gemini API free key 250/day (Flash only); Vertex Express free for 90 days — [Gemini CLI quotas and pricing](https://www.geminicli.com/docs/resources/quota-and-pricing.md)
- Colab joined Google AI plans on 2026-09-22: subscribers get "priority access to faster accelerators and more powerful machines"; Ultra gets "uninterrupted background execution and Premium GPU access"; existing Colab subscriptions unchanged and stackable — [Google Developers Blog](https://developers.googleblog.com/colab-is-now-part-of-your-google-ai-plan/)
- Colab FAQ: free and paid runtimes generally max 12 hours; Pro+ "continuous code execution for up to 24 hours"; limits unpublished; AI-plan units add to the same balance as Colab Pro/Pro+; SSH shells / remote desktops are disallowed without a positive compute-unit balance; Data Science Agent plans, executes and self-corrects — [Colab FAQ](https://research.google.com/colaboratory/faq.html)
- Colab standalone tiers (secondary source, 2026-11-24): Pay As You Go $9.99 for 100 units or $49.99 for 500; Pro $9.99/month for 100 units; Pro+ $49.99/month for 600 units with background execution up to 24 h; unused units expire after 90 days; idle VMs keep burning units; `/content` wiped at VM stop — [Flavio Copes](https://flaviocopes.com/google-colab.md)
- Colab MCP Server (announced 2026-03-17, open source): lets any MCP agent add/reorder cells, write and run code and pip-install in a Colab notebook; configured via `uvx git+https://github.com/googlecolab/colab-mcp`; a Colab notebook must be open in the browser; Gemini CLI and Claude Code named as example agents — [Google Developers Blog](https://developers.googleblog.com/en/announcing-the-colab-mcp-server-connect-any-ai-agent-to-google-colab/)
- google-colab-cli 0.8.0 (2026-11-10), Apache-2.0, Python >=3.12 — [PyPI google-colab-cli](https://pypi.org/project/google-colab-cli/)
- Colab CLI (released 2026-06-05; Linux/macOS only): `colab new --gpu T4`, `colab exec`, `colab run --gpu A100 script.py`, `colab ssh`, `colab stop`, `colab usage`; ships a `colab-operator` skill and AGENTS.md for Claude Code / Codex (secondary source) — [dev.to](https://dev.to/jovan_chan_9500711396d4e6/google-colab-cli-run-ai-agents-on-cloud-gpus-2026-4c7j)

### Inferences
- With Ultra 20x, 2,000 units buys on the order of 1,000+ hours of T4/L4 or ~200 hours of the 96 GB G4 per month (using the secondary burn rates), which comfortably covers GPU state-vector and QML experiments; the $100/month Cloud credit could alternatively fund Vertex/Compute Engine GPUs or Gemini API calls.
- Agent control of Colab has two official paths: colab-mcp (interactive notebook, needs an open browser tab) and google-colab-cli (headless, scriptable, better for Claude Code automation).
- The Gemini CLI line item does not appear in Google's plan table; quota is documented on the CLI's own docs site, suggesting it is a side benefit tied to sign-in rather than a headline feature.

### Gaps
- Jules: no late-2026 source for task limits or whether it is still bundled; not mentioned on any fetched Google page. UNVERIFIED.
- Deep Think availability/quota and exact Gemini app limits: not on fetched pages.
- Whether "Gemini 4 Carbon/Neon/Hydrogen" are available via API under the subscription (versus pay-per-token) not confirmed.
- colab-mcp licence not confirmed (blog only says open source).
- Exact compute-unit burn rates for A100/H100 conflict across secondary sources; Google publishes none.

---

## 5. Agent tooling for quantum (MCP servers, Claude Code, Gemini CLI, skills)

### Takeaway
IBM maintains an official, Apache-2.0 set of Qiskit MCP servers (core, Runtime, Docs, Transpiler, plus community Gym) with a Claude Code skill in the repo; the Qiskit Code Assistant service and its MCP server were discontinued in 2026. Outside IBM, quantum MCP servers are small community projects (stim, CUDA-Q docs, Quantinuum Nexus) or commercial (Conductor's coda-mcp), so a workbench should expect to rely on Claude Code's generic capabilities (skills, subagents, hooks, headless mode, cloud sessions) plus thin custom wrappers.

### Cited Findings

**Qiskit MCP servers (official)**
- Repo github.com/Qiskit/mcp-servers: Apache-2.0, 41 stars, 774 commits; servers: Qiskit (circuits, transpile, QASM3/QPY), IBM Runtime (hardware access), IBM Transpiler (AI routing/optimisation), Docs (search, no auth), Gym (community, RL synthesis); works with Claude Code, IBM Bob, Claude Desktop, Cline; includes `.claude/skills/qiskit-mcp-dev`, AGENTS.md, LangChain examples and a multi-agent "Quantum Volume Finder" — [Qiskit/mcp-servers](https://github.com/Qiskit/mcp-servers)
- Install: `pip install qiskit-mcp-servers[all]` or per server; Runtime and Transpiler servers need `QISKIT_IBM_TOKEN`; Python 3.10+ (3.11+ recommended) — [IBM docs: Qiskit MCP servers](https://quantum.cloud.ibm.com/docs/guides/qiskit-mcp-servers)
- Versions: qiskit-mcp-servers 0.12.1, qiskit-mcp-server 0.3.2, qiskit-ibm-runtime-mcp-server 0.6.2, qiskit-gym-mcp-server 0.4.2 (all 2026-10-08); qiskit-docs-mcp-server 0.3.0 and qiskit-ibm-transpiler-mcp-server 0.4.1 (2026-07-13); transpiler and gym servers require Python <3.14 — [meta](https://pypi.org/project/qiskit-mcp-servers/), [core](https://pypi.org/project/qiskit-mcp-server/), [runtime](https://pypi.org/project/qiskit-ibm-runtime-mcp-server/), [gym](https://pypi.org/project/qiskit-gym-mcp-server/), [docs](https://pypi.org/project/qiskit-docs-mcp-server/), [transpiler](https://pypi.org/project/qiskit-ibm-transpiler-mcp-server/)
- Qiskit Code Assistant: IBM announced the preview service and its VS Code / JupyterLab extensions will be discontinued and archived; models remain available for local use (announcement dated 2026-05-29 on the page, listed 2026-04-29 in the index) — [IBM announcement](https://quantum.cloud.ibm.com/announcements/en/product-updates/2026-04-28-qiskit-code-assistant-service-to-sunset)
- The Code Assistant MCP server "has been removed" from the repo and its PyPI package (0.4.0, 2026-04-20) is archived — [Qiskit/mcp-servers](https://github.com/Qiskit/mcp-servers), [PyPI](https://pypi.org/project/qiskit-code-assistant-mcp-server/)

**Community / third-party quantum MCP**
- stim-mcp-server 0.1.5 (2026-04-01, STALE): 8 tools (create_circuit, append_operation, sample_circuit, analyze_errors, get_circuit_diagram, inject_noise, generate_circuit, hello_quantum); self-described "experimental", 0 stars — [PyPI](https://pypi.org/project/stim-mcp-server/), [GitHub DeDuckProject/stim-mcp](https://github.com/DeDuckProject/stim-mcp)
- cudaq-docs-mcp 0.1.7 (2026-08-25), Apache-2.0, community ("not affiliated with NVIDIA"): version-pinned CUDA-Q docs/API/examples from a local SQLite index — [NVIDIA forum post](https://forums.developer.nvidia.com/t/open-source-project-cudaq-docs-mcp-an-mcp-server-to-give-ai-coding-assistants-version-pinned-cuda-q-docs/379853), [PyPI](https://pypi.org/project/cudaq-docs-mcp/)
- qnexus-mcp 0.2.0 (2026-07-23), Apache-2.0, "Not affiliated with Quantinuum" — [PyPI qnexus-mcp](https://pypi.org/project/qnexus-mcp/)
- coda-mcp 0.2.2 (2026-05-03, STALE), MIT on PyPI, by Conductor Quantum: simulation, transpilation across Qiskit / CUDA-Q / Cirq / PennyLane / Braket / PyQuil, OpenQASM 3 export, resource estimation, QPU access; requires a Coda account and API token — [PyPI coda-mcp](https://pypi.org/project/coda-mcp/), [Quantum Computing Report](https://quantumcomputingreport.com/conductor-quantum-launches-coda-mcp-to-integrate-quantum-tools-with-ai-agents/)
- Amazon Braket notebook instances ship Kiro CLI, an `amazon-braket` agent skill (in the Agent Toolkit for AWS repo), the AWS MCP Server and a Jupyter MCP server pre-configured — [Braket docs: notebook agents](https://docs.aws.amazon.com/braket/latest/developerguide/braket-notebook-agents.html)
- A community Braket MCP server exists at github.com/petertilsen/amazon-braket-mcp-server (cited as prior work); research prototype "Quantum Execution MCP Server" (Waseda/NVIDIA/AIST) drives CUDA-Q on ABCI-Q and Quantinuum H2-1E from a local LLM: QAOA 5/5 runs succeeded, GHZ 6/8, failures from malformed JSON; no repo linked — [arXiv 2604.08318](https://arxiv.org/html/2604.08318v1)
- jupyter-mcp-server 2.2.6 (2026-11-17), BSD-3 — [PyPI jupyter-mcp-server](https://pypi.org/project/jupyter-mcp-server/)
- No PyPI packages named `pennylane-mcp`, `amazon-braket-mcp-server`, `awslabs.amazon-braket-mcp-server` exist — [PyPI 404](https://pypi.org/project/pennylane-mcp/)

**Skills**
- K-Dense "Scientific Agent Skills" (renamed from claude-scientific-skills): MIT, 54.9k stars, 177 skills at release 2.72.0, includes Qiskit, PennyLane, Cirq and QuTiP skills; install `npx skills add K-Dense-AI/scientific-agent-skills` — [GitHub](https://github.com/K-Dense-AI/claude-scientific-skills)

**Claude Code**
- Docs pages: [skills](https://code.claude.com/docs/en/skills.md), [subagents](https://code.claude.com/docs/en/sub-agents.md), [hooks](https://code.claude.com/docs/en/hooks-guide.md), [MCP](https://code.claude.com/docs/en/mcp.md), [headless](https://code.claude.com/docs/en/headless.md), [plugins](https://code.claude.com/docs/en/plugins/overview.md), [routines (cloud scheduled tasks)](https://code.claude.com/docs/en/routines.md), [agent teams](https://code.claude.com/docs/en/agent-teams.md), [GitHub Actions](https://code.claude.com/docs/en/github-actions.md); Jupyter support is a section of the [VS Code page](https://code.claude.com/docs/en/vs-code.md) — index: [docs map](https://code.claude.com/docs/en/claude_code_docs_map.md)
- Cloud sessions: available on Pro, Max, Ultra and Team plans; run on Anthropic-managed VMs, keep running when the laptop is closed, no separate VM charge, share plan rate limits; `claude --cloud` starts one, `--teleport` pulls it into a terminal — [Claude Code on the web](https://code.claude.com/docs/en/claude-code-on-the-web.md)
- Cloud VM: Ubuntu 24.04 x86_64, 4 vCPUs, 16 GB RAM, 30 GB disk; Python with pip/poetry/uv, Docker, PostgreSQL 16, Redis pre-installed; default "Limited" network level allowlists package registries including pypi.org and GitHub; setup scripts are snapshot-cached if they finish within about five minutes; Bash default timeout 2 min, max 10 min (raisable via env vars); no GPU is mentioned — [Cloud environments](https://code.claude.com/docs/en/cloud-environments.md)
- claude-agent-sdk (Python) 0.2.189 (2026-11-25), MIT — [PyPI claude-agent-sdk](https://pypi.org/project/claude-agent-sdk/)

### Inferences
- The maintained, vendor-backed agent surface is essentially Qiskit-only. For stim/QEC, PennyLane and CUDA-Q the practical pattern is: a Claude Code skill (instructions + version pins + known-breaking-change notes) + direct Python execution, rather than depending on low-star MCP servers.
- A Claude Code cloud session (4 vCPU / 16 GB, no GPU) can hold ~29-qubit state vectors and all stabilizer/QEC work; GPU jobs should be delegated to Colab via google-colab-cli or colab-mcp, or to Braket/qBraid simulators.
- vendor quantum cloud API hosts (IBM, Braket, IQM) are probably not on the default cloud-session allowlist and would need adding as allowed domains (not checked against the full allowlist).
- Docs-pinning MCP servers (qiskit-docs, cudaq-docs-mcp) directly target the main LLM failure mode in this field: stale API knowledge.

### Gaps
- Tool-level inventory of each Qiskit MCP server not captured.
- Maintenance status of community servers beyond PyPI dates is unknown (GitHub activity not readable).
- Did not find an official PennyLane, Cirq, NVIDIA or Quantinuum MCP server; absence is from one search, not exhaustive.
- Claude Code sandboxing has no dedicated page in the portion of the docs map I could read (map truncated); devcontainer and Agent SDK doc pages likewise unconfirmed.
- Gemini CLI version, licence and extension/MCP details not fetched; Antigravity specifics not researched.

---

## 6. Reproducible research publishing stack

### Takeaway
The Jupyter-native route is Jupyter Book 2 (now built on the MyST Document Engine) with uv for environments; Quarto, marimo and JupyterLab all have current releases. I did not gather evidence on how well-regarded quantum blogs/repos are structured, so that part remains open.

### Cited Findings
- Jupyter Book 2 "is built on the MyST Document Engine"; `pip install jupyter-book`, `jupyter book init`, `jupyter book start`; executes Python/R/Julia at build time; live outputs via JupyterHub, Binder or in-browser Python; upgrade guide from v1 — [jupyterbook.org](https://jupyterbook.org/)
- jupyter-book 2.2.0 (2026-11-25); mystmd 1.15.0 (2026-12-01, MIT) — [jupyter-book](https://pypi.org/project/jupyter-book/), [mystmd](https://pypi.org/project/mystmd/)
- quarto-cli 1.11.9 on PyPI (2026-11-02), MIT, "built on Pandoc" — [PyPI quarto-cli](https://pypi.org/project/quarto-cli/)
- marimo 0.26.1 (2026-12-03), Apache-2.0, Python >=3.11, "reactive notebooks and apps" — [PyPI marimo](https://pypi.org/project/marimo/)
- uv 0.13.12 (2026-12-01), MIT OR Apache-2.0 — [PyPI uv](https://pypi.org/project/uv/)
- JupyterLab 4.6.7 (2026-12-03) — [PyPI jupyterlab](https://pypi.org/project/jupyterlab/)
- uv is pre-installed in Claude Code cloud sessions and is the documented install path for colab-mcp (`uvx`) and google-colab-cli (`uv tool install`) — [Cloud environments](https://code.claude.com/docs/en/cloud-environments.md), [Colab MCP blog](https://developers.googleblog.com/en/announcing-the-colab-mcp-server-connect-any-ai-agent-to-google-colab/)
- Colab wipes `/content` when a VM stops, so artefacts must be checkpointed to Drive/Cloud Storage — [Flavio Copes](https://flaviocopes.com/google-colab.md)

### Inferences
- uv fits this workbench better than a single conda/pixi env for the pure-PyPI stack (every package in section 1 has wheels), with dependency groups or separate projects for the conflicting side envs (GPU/CUDA-Q; mitiq/pennylane-qiskit). pixi/conda becomes relevant only for CUDA-Q multi-GPU (MPI via conda is NVIDIA's documented route).
- uv lockfiles plus pinned Python 3.12 give agents a deterministic target and neutralise most "LLM wrote code for an older API" failures when combined with docs MCP servers.

### Gaps
- pixi current version/licence; Quarto latest from quarto.org; devcontainer practices; Colab badge conventions; Zenodo-GitHub DOI workflow; GitHub Pages deployment specifics: none fetched from primary sources today.
- No survey performed of how respected quantum blogs/repos (e.g. PennyLane demos, Qiskit tutorials, Gidney's blog, Error Correction Zoo) are structured.
- marimo vs Jupyter interoperability for quantum libraries and agent editing not researched.

---

## 7. Known pitfalls

### Takeaway
The main traps are (a) stale API knowledge in LLMs given Qiskit's 2.0 removals and the churn in Runtime/primitives, (b) version-pin collisions between bridge packages, (c) tiny free hardware budgets against steep pay-as-you-go rates, and (d) silently burning Colab units.

### Cited Findings
- Qiskit 2.0 removed: `qiskit.pulse` (and calibrations on QuantumCircuit/Target/DAGCircuit), `BackendV1`, the `qobj` module, V1 Sampler/Estimator reference primitives, `Instruction.c_if()` / `condition` (use `IfElseOp` / `if_test`), `duration`/`unit` on instructions, `qiskit.circuit.classicalfunction`, `compiler.sequence` / `compiler.schedule`, 32-bit platforms — [Qiskit 2.0 release notes](https://quantum.cloud.ibm.com/docs/en/api/qiskit/release-notes/2.0)
- Qiskit 2.7 will drop Python 3.10 — [Qiskit 2.6 summary](https://www.ibm.com/quantum/blog/qiskit-2-6-release-summary)
- qiskit-ibm-runtime now depends on samplomatic and qiskit-mitigation and has been renamed in its summary to "IBM Quantum Compute" client; a new Executor primitive arrived May 2026 — [PyPI qiskit-ibm-runtime](https://pypi.org/project/qiskit-ibm-runtime/), [IBM product updates](https://quantum.cloud.ibm.com/announcements/product-updates)
- IBM's AI coding assistant service was shut down in 2026 (only local models remain) — [IBM announcement](https://quantum.cloud.ibm.com/announcements/en/product-updates/2026-04-28-qiskit-code-assistant-service-to-sunset)
- Open Plan is 10 minutes per rolling 28 days, us-east only, and has no dry-run mode — [IBM plans overview](https://quantum.cloud.ibm.com/docs/guides/plans-overview)
- IBM Pay-As-You-Go is $96 per minute — [IBM pricing](https://www.ibm.com/quantum/pricing)
- "All jobs need to wait in the queue"; batches have a maximum wall-clock time after which queued jobs are cancelled; usage limits depend on plan — [IBM execution modes FAQ](https://quantum.cloud.ibm.com/docs/en/guides/execution-modes-faq.md)
- Best free IBM device cited: ibm_kingston median two-qubit error 2.03e-3 — [IBM Open Plan updates](https://www.ibm.com/quantum/blog/open-plan-updates)
- Braket: $0.30 per task regardless of size; IonQ Forte $0.08/shot; reservations $2,500-$7,000/hour; free tier covers only 1 simulator-hour/month for 12 months — [Braket pricing](https://aws.amazon.com/braket/pricing/)
- IonQ on Azure: minimum $97.50 per execution when error mitigation is on; on Braket, minimum 2,500 shots per task with error mitigation — [Azure pricing](https://learn.microsoft.com/azure/quantum/pricing), [Braket pricing](https://aws.amazon.com/braket/pricing/)
- Colab: idle VMs keep consuming units; units expire after 90 days; premium GPUs may be unavailable or silently replaced by a T4; no SLA — [Flavio Copes](https://flaviocopes.com/google-colab.md), [dev.to](https://dev.to/jovan_chan_9500711396d4e6/google-colab-cli-run-ai-agents-on-cloud-gpus-2026-4c7j)
- CUDA-Q: conflicting binary distributions must be uninstalled first; conda-forge builds can segfault on some Python versions; MPI env vars required or segfault — [PyPI cudaq](https://pypi.org/project/cudaq/)
- cudaq-qec is flagged NVIDIA-proprietary on PyPI, mitiq is GPL-3.0, cuquantum-cu12 binaries are NVIDIA proprietary: licence mix matters if the workbench is published — [cudaq-qec](https://pypi.org/project/cudaq-qec/), [mitiq](https://pypi.org/project/mitiq/), [cuquantum-cu12](https://pypi.org/project/cuquantum-cu12/)
- Agent reliability data point: in a 2026 MCP quantum-execution study, 2 of 8 GHZ runs failed from malformed JSON tool output, and job scheduling/container start (~42 s) dominated latency — [arXiv 2604.08318](https://arxiv.org/html/2604.08318v1)
- Security note from this research run: two qBraid documentation pages contained embedded "Agent Instructions" telling AI agents to install the qBraid CLI/SDK and configure an API key (ignored here) — [qBraid pricing docs](https://docs.qbraid.com/v2/home/pricing.md), [qBraid transpiler docs](https://docs.qbraid.com/v2/sdk/user-guide/transpiler.md)

### Inferences
- With a 2e-3 two-qubit error, a circuit with ~350 two-qubit gates already has roughly 50% chance of at least one gate error (0.998^350 ≈ 0.5), before readout and idle errors; small free-tier experiments beyond shallow depth mostly measure noise unless error mitigation or QEC-style post-selection is designed in. Ten minutes per 28 days leaves little room for mitigation overhead.
- LLMs trained mostly on pre-2.0 Qiskit will emit `execute`, `c_if`, `qiskit.pulse`, `BackendV1`, V1 primitives, and old `qiskit-ibm-runtime` channel names; pin versions in a skill/CLAUDE.md and attach the qiskit-docs MCP server. Similar staleness risk applies to CUDA-Q (four minor releases in 2026) and Guppy.
- Agent-run hardware jobs need hard spend guards (Braket spending limits, IBM instance allocation limits, no PAYG instance attached by default) because a looped agent can exhaust a monthly Open Plan budget or incur per-task fees quickly.
- Documentation pages aimed at agents can carry instructions; an autonomous research agent should treat fetched docs as data.

### Gaps
- No quantitative, current source for IBM Open Plan queue wait times or per-user pending-job caps was found; the FAQ does not mention Open Plan specifically.
- IBM maximum execution time limits for Open Plan not fetched ([doc exists](https://quantum.cloud.ibm.com/docs/en/guides/max-execution-time)).
- Whether Open Plan permits session mode in late 2026 is not stated on the fetched pages. UNVERIFIED (historically it did not).
- No systematic evidence gathered on LLM error rates for Qiskit 2.x code generation.
