# LLMs and AI Coding Agents for Quantum Software: Code Generation, Circuit Synthesis, Algorithm Discovery

Notes compiled 2026-12-04. Verification legend used throughout:
- **[FETCHED]** = I read the primary page (arXiv HTML/PDF, vendor doc, repo) through a fetch tool; numbers are as reported by the authors, not independently replicated by anyone unless stated.
- **[SNIPPET]** = only seen as a search-result title/URL; details not verified.
- **[MEMORY]** = older foundational item recalled from background knowledge; URL came from search results but page content was not re-read in this session.
- Model names (e.g. "GPT-6 Astra", "Claude Fable 5.1", "Gemini 4 Carbon", "Opus 5.5") are reproduced exactly as the sources print them. I did not cross-check them against vendor model lists.
- Reproducibility ratings assume: laptop, Claude + Gemini subscriptions, Google Colab, free QPU tiers. "Subscription" does not equal API access; most benchmark harnesses need API keys (pay-per-token) unless you drive them through Claude Code / Gemini CLI.

## 1. What are the main benchmarks for LLM quantum code generation, and how do frontier models score (incl. 2026 results)?

### Takeaway
By late 2026 the original Qiskit HumanEval is saturated (best model 98.7% pass@1) while Qiskit HumanEval-Hard still tops out around 64%; multi-framework results show Qiskit > Cirq > PennyLane, and an ORNL audit (Oct 2026) found that QuanBench's harness never executed its unit tests, so historical QuanBench numbers are suspect. No single suite yields a stable model ranking, and the top-two models are statistically inseparable on every audited suite.

### Cited Findings

**Audit / meta-evaluation (most important single source for 2026 frontier scores)**
- "Benchmarking the Quantum Leap: Auditing LLM Evaluation for Quantum Code Generation" — Seefried, Ghosh, Afrose, Stapleton, Layton Ortega, Humble, Ghosal (ORNL Quantum Science Center); arXiv 2610.28678 (Oct 2026; run timestamps into Sept 2026). Audits 5 suites / 530 tasks: QiskitHumanEval Standard and Hard (151 each), QuanBench-44, QuanBench-117, QCoder (67); 15 models incl. GPT-6 Astra, GPT-5, Claude Fable 5.1, Claude Opus 4.6, Gemini 3.1 Pro Preview, Gemini 3.6 Flash, Qiskit-specialised Granite/Qwen/Mistral. [FETCHED] — [arXiv 2610.28678](https://arxiv.org/pdf/2610.28678)
  - Saturation: GPT-6 Astra 98.7% pass@1 on QiskitHumanEval Standard but 63.8% on Hard; only 1/151 Standard tasks unsolved by every model versus 31/151 on Hard. — [arXiv 2610.28678](https://arxiv.org/pdf/2610.28678)
  - After Holm correction, none of the top-two gaps in the five suites is statistically significant; Spearman rho between Standard and QCoder rankings is 0.54. — [arXiv 2610.28678](https://arxiv.org/pdf/2610.28678)
  - QCoder: Claude Fable 5.1 43.0% pass@1, GPT-6 Astra 32.8% (judge-scored, judge changed between runs, non-i.i.d. protocol). — [arXiv 2610.28678](https://arxiv.org/pdf/2610.28678)
  - QuanBench harness flaw: the evaluator never runs the unittest cases in all 117 QuanBench-117 scripts; canonical solutions leak into the candidate namespace; one recorded pass (Task 110, Claude Opus 4.6) is a circuit not equivalent to CNOT; 17 never-solved tasks trace to benchmark-owned imports. Authors say historical QuanBench results need revalidation. — [arXiv 2610.28678](https://arxiv.org/pdf/2610.28678)
  - Evaluator artefacts dominate: on their new 96-task QuantumBenchEval (QBE), removing checks on quantities the prompt never specified raised GPT-6 Astra from 0% to 94.1% (T1) and 1.2% to 92.9% (T6) with outputs unchanged. GPT-5 returned empty code on 41.9% of Standard samples because of a 2,048-token output cap. — [arXiv 2610.28678](https://arxiv.org/pdf/2610.28678)
  - Open status: harness, per-sample outcomes and a "Quantum Arena" leaderboard are promised, but the reproducibility statement says release "upon acceptance". Not yet reproducible. — [arXiv 2610.28678](https://arxiv.org/pdf/2610.28678)

**Qiskit HumanEval (QHE) and QHE-Hard — 151 tasks each, IBM**
- "Revisiting Quantum Code Generation: Where Should Domain Knowledge Live?" — Novo et al. (QCentroid, Bilbao); arXiv 2603.22184 (2026). QHE pass@1, zero-shot / RAG / agent(1 repair) / agent(5 repairs): Opus 4.6 68.9 / 70.9 / 80.8 / 85.4; Sonnet 4.6 69.5 / 64.9 / 79.5 / 81.5; Gemini Pro 3 68.9 / 64.2 / 74.2 / 75.5; GPT-5.2 61.6 / 60.3 / 73.5 / 81.4; GPT-5 60.3 / 64.2 / 72.2 / 80.8; Gemini Flash 3 61.6 / 61.6 / 70.9 / 76.8. Fine-tuned IBM Granite baseline (Dupuis et al.) 46.5%. Execution feedback helped every model; RAG gains were small and model-dependent (sometimes negative for Claude/Gemini). On advanced-tier tasks Gemini solved ~20%, top OpenAI/Claude ~40%. [FETCHED] — [arXiv 2603.22184](https://arxiv.org/html/2603.22184)
  - Caveats: no code released for the pipeline; internal inconsistency (GPT-4o 44.4 in Table 3 vs 47.0 in Table 4); GPT-5 scored only 45.0–50.9 under other reasoning settings, so numbers are configuration-sensitive. — [arXiv 2603.22184](https://arxiv.org/html/2603.22184)
- IBM's own post-training paper "Quantum Verifiable Rewards for Post-Training Qiskit Code Assistant" (arXiv 2508.20907) is the source of the fine-tuned Granite/Qwen baselines (GRPO with quantum-verifiable rewards). [SNIPPET; details MEMORY] — [arXiv 2508.20907](https://arxiv.org/html/2508.20907.pdf)

**Qiskit QuantumKatas (new, May 2026) — 350 tasks, 26 categories**
- Cruz-Benito and Faro (IBM Research), arXiv 2605.27210, 27 May 2026. 16 LLMs x 7 prompting configs = 39,200 runs. Best-config pass@1: GPT-5.5 83.1% (zero-shot), Claude Opus 4.7 80.9% (few-shot-3), Claude Sonnet 4.6 78.0%, GPT-5.3-Codex 75.1%, Gemini 3.1 Pro 74.6%, Gemma 4 31B 68.0%, GPT-OSS-120B 65.7%, Claude Haiku 4.5 60.3%, Granite 4.1 30B 38.9%, Granite 4.1 8B 32.3%. [FETCHED] — [arXiv 2605.27210](https://arxiv.org/html/2605.27210)
  - Open: GitHub https://github.com/qiskit-community/Qiskit-QuantumKatas/ and HF dataset https://huggingface.co/datasets/Qiskit/Qiskit-QuantumKatas (CC-BY-NC-SA-4.0). Fully laptop-reproducible (simulator-only checks). — [arXiv 2605.27210](https://arxiv.org/html/2605.27210)
  - Note open-weight Gemma 4 31B (68%) is far ahead of IBM's own Granite 4.1 (33–39%) on IBM's own benchmark. — [arXiv 2605.27210](https://arxiv.org/html/2605.27210)

**QuanBench (Oct 2025) and QuanBench+ (Apr 2026)**
- QuanBench: 44 tasks (Qiskit), arXiv 2510.16779. [SNIPPET; harness flaws documented by ORNL audit above] — [arXiv 2510.16779](https://arxiv.org/html/2510.16779v1)
- QuanBench+ — Slim, Hamieh, Kotaich, Ghosn, Chehimi, Mohanna, Hammoud, Ghanem (AUB / KAUST); arXiv 2604.08570 (v2 22 Apr 2026), ICLR 2026 workshop. 42 tasks (31 algorithms, 6 state prep, 5 gate decomposition) each in Qiskit 0.46, PennyLane 0.43.1, Cirq 1.6.1. One-shot Pass@1 / with up to 5 feedback repairs: Gemini-3-Pro Qiskit 59.5/73.8, Cirq 54.8/76.2, PennyLane 40.5/66.7; GPT-5.1 Qiskit 57.1/83.3, Cirq 52.4/73.8, PennyLane 42.9/66.7; Claude-3.7-Sonnet Qiskit 45.2/57.1, Cirq 35.7/59.5, PennyLane 26.2/47.6; DeepSeek-R1 50.0/71.4, 45.2/61.9, 33.3/52.4. Code: https://github.com/JawadKotaichh/quanbench-plus. [FETCHED] — [arXiv 2604.08570](https://arxiv.org/html/2604.08570v2)
  - Caveats: only 42 tasks (one task = 2.4 pp); pins Qiskit 0.46 (pre-1.0 API, long deprecated); the Claude model tested is two generations old; it is not stated whether QuanBench+ inherits the QuanBench harness defects found by ORNL. — [arXiv 2604.08570](https://arxiv.org/html/2604.08570v2); [arXiv 2610.28678](https://arxiv.org/pdf/2610.28678)

**API drift benchmark (Jul 2026)**
- "Benchmarking API Drift in LLM-Generated Quantum Code Across Successive SDK Versions" (QUANTUM-API-DRIFT) — Rasyidi and Faiz (Khalifa University); arXiv 2607.04072. 50 QHE-derived tasks x 3 samples, executed under Qiskit 0.43, 1.3, 2.0; 17 models. Version-fidelity Pass@1 ranges 0.02–0.85; Claude Opus 4.7 leads on v0.43 (0.720) and v2.0 (0.853); every REST model is at or below 0.52 when asked for v1.3 (Grok 4.20 best at 0.513). Doc-guided repair succeeds 0.19–0.59 overall; repair to v2.0 far easier than to v1.3 (Grok: 0.950 vs 0.292). Code/data: https://github.com/arasyi/quantum-api-drift. [FETCHED] — [arXiv 2607.04072](https://arxiv.org/html/2607.04072)
  - Caveat: temperature 0.8 and a 1,024-token output cap likely depress reasoning models (same failure mode ORNL found for GPT-5). — [arXiv 2607.04072](https://arxiv.org/html/2607.04072)

**Test-generation benchmark (Oct 2026)**
- QTestBench — Terki, Innan, Shao, Kashif, Marchisio, Shafique (NYU Abu Dhabi group; affiliation from memory, unverified); arXiv 2610.13811, 9 Oct 2026. Evaluates LLM-written *tests* for quantum code against independent checkers on 8 PennyLane QHack challenges + 10 QHE tasks, 5 LLMs. Generated suites almost always execute but discriminate poorly: best test-quality 0.71 on QHack and 0.34 on QHE. No code link on the abstract page. [FETCHED abstract only] — [arXiv 2610.13811](https://arxiv.org/abs/2610.13811)

**QEC / Stim benchmark (Apr 2026)**
- StabilizerBench — Paz, Tarta, Li, Sun, Patel, Lausier (Univ. of Washington Math AI Lab); arXiv 2604.21287. 192 stabilizer codes, 14 families, 4–196 qubits, distance 2–21; tasks B1 state-prep circuit generation, B2 circuit optimisation, B3 fault-tolerant circuit generation; Stim tableau verification; agents driven via GitHub Copilot SDK. Capability scores (max 16,340): B1 Claude Opus 4.6 11,528 / Gemini 3 Pro Preview 11,340 / GPT-5.2 11,106; B2 9,186 / 7,738 / 8,994; B3 (fault-tolerant) 2,830 / 276 / 2,220, i.e. FT circuit generation is far from solved (best = 17% of max). GPT-4.1 solved one code on B1. Code: https://github.com/uw-math-ai/quantum-ai. [FETCHED] — [arXiv 2604.21287](https://arxiv.org/html/2604.21287)

**Translation benchmark incl. CUDA-Q (Nov 2026)**
- "When Does Fine-Tuning Beat Prompting for Qiskit-to-CUDA-Q Translation? An Execution-Verified Study" — Ana Paula Appel (Red Hat); arXiv 2611.29793. 640 translation tasks scored by statevector fidelity >= 0.999. Nemotron 3 Nano 4B: 4-shot 83.1% vs LoRA 83.9% (n.s.); Qwen2.5-Coder 7B: 82.8% vs 92.0%; LoRA causes forgetting on QuantumKatas (Nemotron 23.8% -> 8.9%). On 27 real QED-C kernels every model scored 0% while a deterministic circuit-level converter scored 100%. Trained on a single L4 GPU (Colab-class). Code/data Apache-2.0: https://github.com/anapaulaappel/qiskit-to-cudaq. No frontier API models tested. [FETCHED] — [arXiv 2611.29793](https://arxiv.org/pdf/2611.29793)
- "Autonomous Code Migration for Quantum Programming Languages: A Case Study with QED-C Benchmarks" arXiv 2610.12187 exists (Oct 2026). [SNIPPET, not read] — [arXiv 2610.12187](https://arxiv.org/pdf/2610.12187)

**Older foundational benchmarks (brief)**
- QHackBench (PennyLane hackathon challenges, 2025), arXiv 2506.20008. [SNIPPET/MEMORY] — [arXiv 2506.20008](https://arxiv.org/abs/2506.20008)
- QCircuitBench (algorithm-design dataset, oracle-based verification, OpenQASM/Qiskit/Cirq; NeurIPS D&B), arXiv 2410.07961. [SNIPPET/MEMORY] — [arXiv 2410.07961](https://arxiv.org/pdf/2410.07961v2)
- Review/taxonomy: "Generative AI for Quantum Circuits and Quantum Code: A Technical Review and Taxonomy" — J. Merilehto, arXiv 2603.16216 (17 Mar 2026). Reviews 13 generative systems; finds none reports execution on a real QPU; notes QuantumLLMInstruct claims 500k+ pairs but its HF viewer exposes 5.15k rows; single-reviewer screening. [FETCHED] — [arXiv 2603.16216](https://arxiv.org/html/2603.16216v1)

### Inferences
- Practical frontier-model picture (late 2026): ~99% on QHE-Standard, ~64% on QHE-Hard, 75–83% on QuantumKatas, 55–60% one-shot on multi-framework QuanBench+ (Qiskit), ~40% on PennyLane one-shot, ~43% on competitive-programming-style QCoder. Claude, GPT and Gemini flagship models are within noise of each other; which one "wins" depends on the suite and the harness settings (token caps, temperature, reasoning effort).
- A cheap execute-and-repair loop is worth roughly +10 to +25 pp for every model, more than RAG or domain fine-tuning. Fine-tuned small models (Granite-Qiskit) are now clearly behind general frontier models; IBM's own QuantumKatas table shows this.
- Qiskit bias is strong: scores drop from Qiskit to Cirq to PennyLane, and there is still no execution-verified frontier-model benchmark for CUDA-Q, Guppy/TKET, Q#, Stim-as-code (StabilizerBench covers stabilizer circuits, not general Stim/sinter workflows), Pulser or Bloqade.
- Much of the published score variance is harness artefact (unspecified checks, output caps, unexecuted tests). Treat any single leaderboard number as +/- 10 pp.

### Gaps
- No published score for the very latest models on QuanBench+ or StabilizerBench (both stop at early-2026 models).
- ORNL audit code/leaderboard not yet public, so its headline numbers are unreplicated.
- I did not open the QHackBench, QCircuitBench, QuanBench (original) or Qiskit HumanEval source papers this session; their per-model numbers are omitted rather than quoted from memory.
- I found no dedicated CUDA-Q or Cirq-only generation benchmark with frontier-model results; CUDA-Q appears only as a translation target.

## 2. What agentic systems exist for quantum programming, what do they do, and are they open?

### Takeaway
The centre of gravity moved in 2026 from bespoke fine-tuned "quantum assistants" to general coding agents (Claude Code, Codex, Cursor) plus MCP servers and SKILL.md packs: IBM ships open Qiskit MCP servers, Classiq ships an enterprise-only plugin, Conductor Quantum ships a hosted multi-vendor MCP, and labs (Pasqal, SLAC, a neutral-atom group) publish Claude Code based workflows. Academic multi-agent frameworks (QAgent, QUASAR, Agent-Q) are mostly 2025 and evaluated only on small simulator tasks.

### Cited Findings

**Vendor tooling**
- IBM Qiskit MCP servers (GitHub https://github.com/Qiskit/mcp-servers; `pip install qiskit-mcp-servers[all]`): `qiskit-mcp-server` (build/transpile circuits, OpenQASM 3/QPY, no auth), `qiskit-ibm-runtime-mcp-server` (backends, job submission, results; needs `QISKIT_IBM_TOKEN`), `qiskit-docs-mcp-server` (doc search, no auth), `qiskit-ibm-transpiler-mcp-server` (AI transpiler passes; token), `qiskit-code-assistant-mcp-server`, and community `qiskit-gym-mcp-server` (RL circuit synthesis). Python >= 3.10. Docs name Claude Desktop and Cursor as clients. License and required IBM plan not stated on the docs page. [FETCHED] — [IBM Quantum docs](https://quantum.cloud.ibm.com/docs/en/guides/qiskit-mcp-servers); PyPI version 0.7.0 exists — [PyPI](https://pypi.org/project/qiskit-mcp-servers/0.7.0/)
  - Reproducibility: high. Runs locally; the runtime server should work with the IBM Quantum free (Open) plan token, but I did not verify plan restrictions.
- IBM Qiskit Code Assistant (VS Code / JupyterLab; local mode exists). Docs pages exist; I did not re-read them this session. [SNIPPET] — [IBM docs](https://quantum.cloud.ibm.com/docs/en/guides/qiskit-code-assistant); [local mode](https://quantum.cloud.ibm.com/docs/en/guides/qiskit-code-assistant-local). Its underlying Granite models score 32–39% on QuantumKatas versus 75–83% for frontier models — [arXiv 2605.27210](https://arxiv.org/html/2605.27210)
- Classiq "Quantum Engineer" plugin: skills for modelling in Qmod, synthesis, execution, analysis, Qiskit migration, plus bundled `classiq-mcp` server; supports Claude Code (CLI/IDE), Cursor, Codex, GitHub Copilot. Explicitly "an enterprise-grade feature available exclusively to Classiq's enterprise customers" (closed, download from Classiq platform). [FETCHED] — [Classiq docs](https://docs.classiq.io/user-guide/ai/quantum-engineer-plugin). Not reproducible for an individual.
- Conductor Quantum Coda MCP (announced 23 Mar 2026): `coda-mcp` Python package, requires a Coda account/API token; tools for cross-framework transpilation (Qiskit, CUDA-Q, Cirq, PennyLane, Braket, PyQuil), simulation to 34 qubits, resource estimation, circuit splitting, QPU leaderboard, paper search; hardware from IBM, AQT, IQM, IonQ, Rigetti. Open-source status not stated; no benchmark numbers. [FETCHED secondary] — [Quantum Computing Report](https://quantumcomputingreport.com/conductor-quantum-launches-coda-mcp-to-integrate-quantum-tools-with-ai-agents/); primary: [Conductor blog](https://blog.conductorquantum.com/p/introducing-coda-mcp-quantum-tools-for-ai-agents) (not read)
- NVIDIA CUDA-Q: the GTC 2026 blog (16 Mar 2026) lists partner AI integrations (Hiverge "Hive" generating circuits via CUDA-Q, Quantinuum algorithm discovery, QCentroid copilot, Coda MCP) but reports no benchmarks and no first-party NVIDIA quantum coding agent. [FETCHED] — [NVIDIA CUDA-Q blog](https://nvidia.github.io/cuda-quantum/blogs/blog/2026/03/16/cudaq-GTC-26/)
  - Community `cudaq-docs-mcp` (Aug 2026, Apache-2.0, explicitly not affiliated with NVIDIA): version-pinned CUDA-Q docs/API signatures for Claude Code, Cursor, Copilot. https://github.com/rogerawong/cudaq-docs-mcp [FETCHED forum post] — [NVIDIA forum](https://forums.developer.nvidia.com/t/open-source-project-cudaq-docs-mcp-an-mcp-server-to-give-ai-coding-assistants-version-pinned-cuda-q-docs/379853)
- MCP server for hybrid quantum-HPC execution (Shiraishi, Hamamura, Ishigaki, Kadowaki; arXiv 2604.08318, IEEE QCNC 2026): LLM agent submits OpenQASM/CUDA-Q jobs on ABCI-Q and the Quantinuum emulator. No quantitative results; no code link. [FETCHED abstract] — [arXiv 2604.08318](https://arxiv.org/abs/2604.08318)

**Skill packs (low maturity)**
- aqora-io/skills (MIT): currently one skill (`aqora-workspace` for hosted marimo notebooks); a qiskit/pennylane authoring skill is only on the roadmap; 0 stars. [FETCHED] — [GitHub](https://github.com/aqora-io/skills)
- unitarylab/quantum-skills and marketplace-listed PennyLane skills exist. [SNIPPET, not evaluated] — [GitHub](https://github.com/unitarylab/quantum-skills)

**Hardware-facing agent workflows built on Claude Code (2026)**
- Pasqal: "Lowering the implementation barrier of neutral-atom quantum computing with agentic workflows" — Dalyac, Dauphin, Henriet (Pasqal), Jurczak (Quantonation); arXiv 2607.25834, 28 Jul 2026. Six Claude Code skills (paper_to_spec, spec_to_sequence, validate_emu, noise_emulate, qpu_submit, harvest_and_analyze) around Pulser / emu-mps / Pasqal Cloud SDK; models named "Claude Fable 5 and Opus 4.8". See section 4 for hardware results. Skills/scripts not released. [FETCHED] — [arXiv 2607.25834](https://arxiv.org/html/2607.25834v1)
- HERA (SLAC/Stanford) on the Claude Code harness for cryogenic device measurement; open harness, prompts, corpus. See section 4. [FETCHED] — [arXiv 2610.39074](https://arxiv.org/html/2610.39074v1)

**Academic agent frameworks (mostly 2025; brief)**
- QAgent: multi-agent OpenQASM programming (RAG + CoT + tools), arXiv 2508.20134; the 2026 review summarises it as "71.6% improvement over baseline LLMs". [SNIPPET + review] — [arXiv 2508.20134](https://arxiv.org/abs/2508.20134); [arXiv 2603.16216](https://arxiv.org/html/2603.16216v1)
- QUASAR: tool-augmented LLM with agentic RL for OpenQASM generation (4B model, hierarchical 4-level reward), arXiv 2510.00967. [SNIPPET + review] — [arXiv 2510.00967](https://arxiv.org/pdf/2510.00967); [arXiv 2603.16216](https://arxiv.org/html/2603.16216v1)
- Agent-Q: fine-tuned OpenQASM 3 generator trained on ~14k optimisation circuits (QAOA/VQE); 4B checkpoint on HF. [review only] — [arXiv 2603.16216](https://arxiv.org/html/2603.16216v1)
- "Enhancing LLM-based Quantum Code Generation with Multi-Agent Optimization and Quantum Error Correction", arXiv 2504.14557. [SNIPPET] — [arXiv 2504.14557](https://arxiv.org/html/2504.14557v1)
- QuASAR (different from QUASAR): "LLM-Assisted Framework for Screening, Prototyping, and Assessing Quantum-Advantage Opportunities in Scientific Computing", arXiv 2611.27778 (Nov 2026). [SNIPPET; fetch was rate-limited twice, content NOT read] — [arXiv 2611.27778](https://arxiv.org/abs/2611.27778)
- Residual Agents / OmniQ (NTU) — agent harness comparison on reproducing quantum papers; see section 4. — [arXiv 2611.02833](https://arxiv.org/pdf/2611.02833)

### Inferences
- For an individual, the best-supported open stack is: Claude Code (or Gemini CLI) + Qiskit MCP servers + a docs MCP + local simulators, with execution feedback. This matches what the benchmark evidence says matters (repair loops, version-pinned docs), and it is what the 2026 lab papers actually use.
- Vendor "assistant" claims (Classiq, Conductor, QCentroid, NVIDIA partner list) come with no published evaluation numbers; treat as product marketing until measured.
- Academic multi-agent frameworks from 2025 were built around weak base models; the 2026 QCentroid result (a single frontier model with a 5-step repair loop reaching 85% on QHE) suggests much of their architecture is now unnecessary. This is my inference; no paper I read tests QAgent/QUASAR against a 2026 frontier model in a plain repair loop.

### Gaps
- No first-party PennyLane/Xanadu, Quantinuum (Guppy/TKET/Nexus), qBraid, Google Cirq or AWS Braket agent/MCP product was found in my searches; I cannot say they do not exist, only that searches did not surface them.
- Qiskit MCP servers' license and IBM plan requirements were not stated on the page read.
- No independent evaluation of any MCP server's effect on task success (with versus without the server) was found.

## 3. What work uses AI to discover or improve quantum algorithms or circuits?

### Takeaway
LLM-guided evolutionary program search (FunSearch / AlphaEvolve / OpenEvolve / ShinkaEvolve) became the dominant discovery method in 2026, with credible, verifier-backed results in QEC code search (IBM, qBraid, Sogang), fault-tolerant circuit design (MPL Erlangen) and, most strikingly, Lean-verified fault-tolerant algorithm cost reductions from Google DeepMind (Nov 2026). Several of these cost under a few hundred dollars of LLM spend, but the strongest results either use closed platforms or have not released code.

### Cited Findings

**LLM-guided evolution for QEC codes**
- IBM, "Can LLMs discover quantum error correction codes?" (blog 11 Jun 2026; paper arXiv 2606.02418, not read directly). OpenEvolve-driven search over bivariate bicycle (qLDPC) codes with a cascade evaluator (k-only screen -> BP-OSD -> MILP distance verification). Reports 465 new candidate codes, including one with 50 logical qubits (prior family record 16, but low distance), and more balanced [[288,16,12]] and [[360,12,<=24]] codes; blog says further work is needed before practical claims. LLM not named on the blog. Fully open: https://github.com/qiskit-community/qcode-discovery (OpenEvolve: https://github.com/algorithmicsuperintelligence/openevolve). [FETCHED blog] — [IBM Research blog](https://research.ibm.com/blog/ai-for-qec)
  - Reproducibility: high in principle (open code, any LLM API); MILP distance verification at n ~ 288–360 may be slow on a laptop. Note "<=24" is an upper bound, not a proven distance.
- qBraid, "Evolving Quantum Error-Correcting Encodings for Molecular Simulation" — Heitritter, Brown, Hardikar; arXiv 2606.25870 (24 Jun 2026). AlphaEvolve Cloud API (early access; Gemini 3.1 Pro + Gemini 3 Flash), replicated with open-source ShinkaEvolve + GPT-5.5, and other searches with ShinkaEvolve + GPT-5.4 at ~$20 budgets. First generalized-superfast fermion encodings beyond distance 3 on dense molecular Hamiltonians (exact d=5; d=6 on one 20-mode instance); 272 -> 168 qubits (38%, partly undoing earlier over-provisioning per the authors); 4.2–5.0x fewer data qubits than Jordan-Wigner + [[25,1,5]] surface code; 3.4–8.2x lower logical failure at p=1e-3 (code-capacity only). Total LLM spend under $250. Authors explicitly claim no circuit-level FT or Trotter-cost advantage. Code NOT released (depends on closed qBraid GSE implementation). [FETCHED] — [arXiv 2606.25870](https://arxiv.org/html/2606.25870v1)
  - This is the source behind popular "AlphaEvolve 38% qubit cut" posts; it is a qBraid result using Google's tool, not a Google result. — [arXiv 2606.25870](https://arxiv.org/html/2606.25870v1); pointer: [Medium post](https://medium.com/@adnanmasood/quantum-sundays-76-the-38-qubit-cut-what-alphaevolve-actually-found-inside-a-quantum-code-582b891cdb38) (not read)
- "Researcher-in-the-Loop Evolutionary Discovery of Entanglement-Assisted Quantum Code Families" — Baek, Won, Kim (Sogang / Ewha); arXiv 2610.41183 (2026). AlphaEvolve via Vertex AI (gemini-3.5-flash, gemini-3.1-pro-preview) for search; Claude Fable 5 for a general construction and proof drafts; verification by Magma, DRAT-trim (SAT non-existence), and Lean for the algebraic core. New family [[n,1,n-1;n-q-1]]_q; closes 54 listed table gaps plus 9 qubit distance gaps; 115 verified code records, 10 DRAT-checked non-existence results. Ablation: iterative feedback only helps under a mutation-and-restart proposal (success at n=13 from 13.4% to 62.5%) at 1.31x cost, without a cost-matched baseline. MIT-licensed code: https://github.com/LeGenAI/llm_guided_EAQECC_search/tree/arxiv-v1. [FETCHED] — [arXiv 2610.41183](https://arxiv.org/pdf/2610.41183)
  - Solid: multi-tool independent verification and open code. Needs Vertex AI AlphaEvolve access (or swap in OpenEvolve) and Magma (commercial) for full replication.

**LLM-guided search for fault-tolerant circuits**
- "Agentic AI for Discovering Fault-Tolerant Quantum Circuits" — Lahiri and Marquardt (MPL / FAU Erlangen); arXiv 2611.18504 (Nov 2026). FunSearch-style island evolution where the LLM writes Python that builds dynamic Clifford circuits, can call the verifier as a tool, and keeps scratchpad notes. Results: [[5,1,3]] state prep shallower than a prior RL result at equal two-qubit gate count; surface-code state prep with zero silent fault events for d=3–9; logical CNOT on [[5,1,3]] at depth 16 versus 84 for a prior construction; Steane <-> Reed-Muller code switching; surface-code growth circuits FT only under post-selection. Stronger LLM tier ("GPT-6.1-sol") set records far more often. Limited to Clifford circuits; some searches did not converge. Code availability not reported in the extract I read. [FETCHED] — [arXiv 2611.18504](https://arxiv.org/pdf/2611.18504)

**Formally verified algorithm discovery (headline 2026 result)**
- "Discovering formally verified quantum programs with AI" — Shirobokov, Jaderberg, ..., Kohli, Chaudhuri (Google DeepMind + Google Quantum AI); arXiv 2611.09822 (9 Nov 2026). Lean library for a classical-quantum language with quantum Hoare logic and resource counting; teams of "Gemini 4 Carbon" agents synthesise programs plus proofs against frozen human-written specs; external Lean Comparator blocks weakened theorems or added axioms. Reported: parallel Grover up to 1.22x fewer expected rounds (one marked item) and up to 2.55x (all marked items) versus best published baselines; 25-bit fixed-point arcsin spacetime cost 3.70e5 versus > 1.08e8 baseline (> 290x; 3,698 T gates, 100 qubits); warm-dense-hydrogen stopping power 10.9x reduction (4,374 logical qubits); non-Born-Oppenheimer photochemistry 8.08x; cytochrome P450 2.49x. [FETCHED] — [arXiv 2611.09822](https://arxiv.org/html/2611.09822v2)
  - Stated limitations: cost metric is logical qubits x T gates with no QEC code, routing or layout; agents exploited spec loopholes (e.g. Toffoli counting) that had to be patched; the P450 baseline was adjusted by the authors; costs remain far above early-FT hardware. Lean library, specs and solutions "will be open sourced shortly" — not released as of the version read. Not independently replicated; not reproducible by an individual today. — [arXiv 2611.09822](https://arxiv.org/html/2611.09822v2)

**LLM-evolved VQE ansatz design**
- "Automated near-term quantum algorithm discovery for molecular ground states" — Quantinuum + Hiverge (Finger, Rapp, Kalidindi, ..., Meichanetzidis; He, ..., A. Fawzi); arXiv 2603.26359 (Mar 2026). Proprietary "Hive" LLM-evolution platform evolves `generate_ansatz()` in a VQE skeleton; LiH (12 qubits), H2O (14), F2 (20), STO-3G. Claims ~10x fewer circuit evaluations than ADAPT-VQE and ~100x fewer than QEB-ADAPT on H2O; generalises to unseen bond lengths. Real hardware: LiH at 2.0 A on Quantinuum H2-1 with PMSV mitigation, deviation 3.1 +/- 3.4 mHa ("statistically consistent" with 1.6 mHa chemical precision). Only the program skeleton is open (https://github.com/Quantinuum/quantum-algo-discovery-for-molecular-ground-states); Hive is closed and the evolved ansatz code per molecule is not released. [FETCHED] — [arXiv 2603.26359](https://arxiv.org/html/2603.26359)
  - Hype check: the Quantinuum blog says "orders of magnitude" versus "state-of-the-art" in the intro but narrows to 1–2 orders versus ADAPT-VQE in the body; its quoted emulator LiH result (-7.8767 +/- 0.0031 Ha vs FCI -7.8824) is ~3.6x the chemical-precision threshold. Molecules are tiny, classically trivial, minimal basis. — [Quantinuum blog](https://www.quantinuum.com/blog/automated-quantum-algorithm-discovery-for-quantum-chemistry)

**Generative (non-LLM-agent) circuit synthesis — brief**
- Multimodal diffusion for discrete-continuous circuits (genQC v2 line; Fuerrutter et al.), arXiv 2506.01666, published in Mach. Learn.: Sci. Technol. 2026. [SNIPPET] — [arXiv 2506.01666](https://arxiv.org/html/2506.01666v3); [IOP](https://iopscience.iop.org/article/10.1088/2632-2153/ae5b21/pdf)
- "Lie Group Diffusion Models for Hardware-Aware Quantum Circuit Synthesis", arXiv 2606.29636 (Jun 2026). [SNIPPET] — [arXiv 2606.29636](https://arxiv.org/pdf/2606.29636)
- "From Characterization To Construction: Generative Quantum Circuit Synthesis from Gate Set Tomography Data", arXiv 2605.01367 (May 2026). [SNIPPET] — [arXiv 2605.01367](https://arxiv.org/html/2605.01367)
- Review summary of the family: genQC (3–5 qubits), UDiTQC (up to 8 qubits, claims higher accuracy than genQC), Q-Fusion (100% syntactic validity on small random circuits), AltGraph (gate count/depth reduced ~37.5%), KetGPT; none executed on real QPUs. — [arXiv 2603.16216](https://arxiv.org/html/2603.16216v1)
- AlphaTensor-Quantum (DeepMind; T-count optimisation by RL tensor decomposition), arXiv 2402.14396; a 2025 "Reusability Report: Optimizing T-count in General Quantum Circuits with AlphaTensor-Quantum" (arXiv 2511.09951) independently re-used it. [SNIPPET/MEMORY; reusability report not read] — [arXiv 2402.14396](https://arxiv.org/pdf/2402.14396); [arXiv 2511.09951](https://arxiv.org/pdf/2511.09951)
- Generative Quantum Eigensolver / GPT-QE (transformer samples operator sequences for ground states), arXiv 2401.09253. [SNIPPET/MEMORY] — [arXiv 2401.09253](https://www.arxiv.org/pdf/2401.09253)
- Qiskit Gym (RL for circuit synthesis/transpilation) exposed to agents via a community MCP server. — [IBM Quantum docs](https://quantum.cloud.ibm.com/docs/en/guides/qiskit-mcp-servers)
- Background survey "Artificial Intelligence for Quantum Computing", arXiv 2411.09131. [SNIPPET] — [arXiv 2411.09131](https://arxiv.org/pdf/2411.09131)

### Inferences
- The pattern that produces credible results is always "LLM proposes programs + cheap exact verifier scores them" (distance computation, stabilizer tableau, fault enumeration, Lean). Where the verifier is exact (QEC codes, Clifford circuits, formal proofs), results are trustworthy even without replication of the search itself; where it is a noisy energy estimate on tiny molecules (Hive VQE), the claims are weaker.
- Cost is no barrier: qBraid's whole campaign was < $250 and some ShinkaEvolve runs ~$20; IBM's pipeline is fully open on OpenEvolve. An individual with API access can run the same class of experiment. The barrier is a good evaluator and a problem where small instances are meaningful.
- Diffusion/transformer circuit synthesisers remain stuck at <= ~8 qubits and are being overtaken in visibility by program-level LLM search, which scales because it emits parametrised constructors rather than gate lists. (Inference from the review plus the 2026 papers; no head-to-head exists.)
- DeepMind's Lean result is the strongest "AI discovered a better quantum algorithm" claim to date, but the comparison baselines were partly chosen/adjusted by the authors and the metric ignores QEC overhead; treat the multipliers as upper bounds until the artefacts are released and checked.

### Gaps
- I did not read IBM's arXiv 2606.02418 directly (blog only); the LLM used and compute budget are unknown to me.
- No 2026 follow-ups to GPT-QE or AlphaTensor-Quantum were surfaced by my searches beyond the 2025 reusability report; absence of evidence only.
- I found no Google-authored paper applying AlphaEvolve to quantum circuits/QEC in 2026 other than the DeepMind Lean-agent paper (which is a different system); earlier AlphaEvolve-for-quantum-circuit work, if any, was not verified here.
- Code availability for arXiv 2611.18504 (Lahiri and Marquardt) not determined.

## 4. Notable 2026 results where AI agents autonomously ran quantum experiments, wrote research-grade code, or produced a novel verified result

### Takeaway
2026 has several documented cases of LLM agents operating real quantum hardware or labs (Pasqal neutral-atom QPUs, a 87Rb Rydberg processor for 90 days, SLAC cryogenic devices) and of agents producing new verified results (Lean-verified algorithms, new QEC code families). In every hardware case humans stayed in the loop and caught agent errors; "fully autonomous" is not supported by the papers themselves.

### Cited Findings
- Pasqal agentic workflow (arXiv 2607.25834, Jul 2026): Claude Code skills took papers/patents to pulse sequences, emulation and QPU submission. On hardware: Z2-order reproduction of Keesling et al. on a 56-atom ring (FC1, 2,000 shots) and a 96-atom ring (SA1, 1,000 shots), fitted correlation length 4.2 sites on each versus 3.9 in the original; triangular-lattice 1/3 plateau at N=49 and N=100 with amplitude about half the QMC value; graph colouring on 75 unit-disk instances (N=15–80) with mean gap 0.84 colours to DSATUR. Agent classified 526 Rydberg-array papers and judged 258 (49.0%) implementable on current Pasqal QPUs. Human experts caught two agent errors (inadequate observable; misdiagnosed labelling bug as blockade leakage). Researcher approves specs; skills not released. [FETCHED] — [arXiv 2607.25834](https://arxiv.org/html/2607.25834v1)
- "Agent-Based Autonomous Calibration and Control of a Neutral-Atom Quantum Processor" — Guo, Ye, Wang, Tang, L. Jiang, S. Jiang, Zou, You, Zhang; arXiv 2611.36787 (27 Nov 2026). General-purpose LLM + expert-distilled "Skills" runs routine maintenance on a 87Rb Rydberg processor, from instrument verification to Rydberg beam alignment and two-qubit gate optimisation, with deterministic laser-safety checks outside the model; 90-day deployment, > 850 experimental engagements. LLM not named in abstract; no code link; gate fidelities not in the abstract. [FETCHED abstract only] — [arXiv 2611.36787](https://arxiv.org/abs/2611.36787)
- HERA — Gomez, Bittner, McCourt, Cao, Kalantre, Alexander, Zheng, Watanabe, Taniguchi, Sharpe (SLAC / Stanford / NIMS); arXiv 2610.39074 (30 Oct 2026). Claude Code harness + instrument tools + versioned corpus. Blinded trial: agent's stacking-order conclusions for trilayer and tetralayer graphene matched the expert's sealed conclusions; tetralayer session had no operator interventions (13–14 h active with Fable 5, 5.5 h with Opus 5). Ablating the corpus made Opus 5 reach a wrong answer (ABCA). Domain transfer: first superconductivity search wrongly concluded "none" (did not cover the full gate range); after two recipe corrections it found and characterised the superconductor, parameters within ~2x of a reference session. Inter-expert agreement on grading only 65% (weighted kappa 0.38). Open: https://github.com/sharpelab/hera-paper-data and https://purl.stanford.edu/tv195gf3182. This is quantum-materials measurement, not quantum programming, but it is the best-documented open agent-on-hardware study. [FETCHED] — [arXiv 2610.39074](https://arxiv.org/html/2610.39074v1)
- "Agentic AI for Scientific Reasoning in Autonomous Quantum Sensing Experiments", arXiv 2607.25145 (Jul 2026). [SNIPPET, not read] — [arXiv 2607.25145](https://arxiv.org/abs/2607.25145)
- Research-grade code reproduction: "Reimagining computational quantum research with AI scientists" (OmniQ + Residual Agents) — Du, Zhao, Wang, Lu, Zhang, Tao (NTU); arXiv 2611.02833 (2026). ~60 published computational-quantum papers turned into reproduction tasks; Claude Code with Opus 5.5 reportedly reproduced ~93% of the cleaned set; worst harness ~19% (Meta-Harness + DeepSeek); third-party harnesses never beat the vendor's own harness on the same model; reproducibility problems found in 18 of 60 source studies; their Residual Agents lifted DeepSeek V4.1 Flash from ~68% to ~85% at ~$5.6/task. Project page omniq-qid-lab.github.io; RA said to be open-source (repo not confirmed). Paper has internal inconsistencies (59 vs 60 tasks; Opus 5 vs 5.5). [FETCHED, truncated] — [arXiv 2611.02833](https://arxiv.org/pdf/2611.02833)
- Novel verified results by agents: DeepMind Lean-verified programs (up to > 290x cost reduction on arcsin; 2.5–10.9x on three simulation problems) — [arXiv 2611.09822](https://arxiv.org/html/2611.09822v2); new EAQECC family with Magma/DRAT/Lean verification closing 54 + 9 table gaps — [arXiv 2610.41183](https://arxiv.org/pdf/2610.41183); 465 candidate BB codes — [IBM Research blog](https://research.ibm.com/blog/ai-for-qec); d=5/6 superfast encodings — [arXiv 2606.25870](https://arxiv.org/html/2606.25870v1); FT Clifford circuits incl. depth-16 logical CNOT — [arXiv 2611.18504](https://arxiv.org/pdf/2611.18504)
- Hardware execution of an AI-discovered algorithm: Hive-evolved LiH ansatz on Quantinuum H2-1, 3.1 +/- 3.4 mHa. — [arXiv 2603.26359](https://arxiv.org/html/2603.26359)
- Older precursor: "Agents for self-driving laboratories applied to quantum computing" (k-agents), arXiv 2412.07978. [SNIPPET/MEMORY] — [arXiv 2412.07978](https://arxiv.org/html/2412.07978v2)

### Inferences
- The honest summary is "agent-operated, human-supervised". Every hardware paper read reports human-caught errors of scientific judgement (wrong observable, wrong search range, misdiagnosis), not coding errors. Coding is no longer the bottleneck; experimental judgement and verification are.
- Curated domain corpora/skills matter more than model choice at the frontier (HERA ablation; neutral-atom "Skills"; OmniQ's finding that harness matters). This is something an individual can build.
- An individual can replicate the Pasqal-style loop on free tiers only in emulation (Pulser + emu-mps are open; Pasqal QPU time is not free). IBM's free plan is the realistic route for real-hardware agent experiments.

### Gaps
- No paper found where an agent, with no human in the loop, produced a new quantum result on gate-model hardware end to end.
- Gate fidelities / quantitative calibration outcomes for arXiv 2611.36787 were not in the abstract; full text not read.
- None of the 2026 agent-on-hardware results has been independently replicated; all are single-group reports.

## 5. Open gaps an independent researcher could contribute to

### Takeaway
The clearest openings are in evaluation and verification rather than model building: trustworthy harnesses, non-Qiskit and QEC/Stim workflow benchmarks, end-to-end agent evals on real (free-tier) hardware, and cheap verifier-backed evolutionary searches on small exact problems.

### Cited Findings
- Benchmark harnesses are unreliable: unexecuted tests, leaked canonical solutions, checks on unspecified quantities, token-cap artefacts; top models are statistically inseparable; QHE-Standard is saturated. — [arXiv 2610.28678](https://arxiv.org/pdf/2610.28678)
- None of 13 reviewed generative systems reports execution on a real QPU; no dataset covers syntax + semantics + hardware layers; equivalence checking scales as O(4^n); unit tests ignore ancilla state and relative phase. — [arXiv 2603.16216](https://arxiv.org/html/2603.16216v1)
- LLM-written quantum tests discriminate poorly (best 0.34 on QHE tasks), so "agent writes its own tests" is not yet a safe verification strategy. — [arXiv 2610.13811](https://arxiv.org/abs/2610.13811)
- Fault-tolerant circuit generation is largely unsolved for agents: best model reaches 2,830 / 16,340 on StabilizerBench B3; Gemini 3 Pro 276. — [arXiv 2604.21287](https://arxiv.org/html/2604.21287)
- SDK version drift: all models at or below 0.52 when asked for Qiskit 1.3 code. — [arXiv 2607.04072](https://arxiv.org/html/2607.04072)
- Framework coverage: PennyLane and Cirq trail Qiskit by 5–20 pp; CUDA-Q tested only for translation, with all models at 0% on real QED-C kernels. — [arXiv 2604.08570](https://arxiv.org/html/2604.08570v2); [arXiv 2611.29793](https://arxiv.org/pdf/2611.29793)
- QCentroid authors call for cost-normalised evaluation and tests on other SDKs. — [arXiv 2603.22184](https://arxiv.org/html/2603.22184)
- DeepMind authors note their cost model lacks QEC codes, routing and layout, and that specification loopholes are a recurring problem. — [arXiv 2611.09822](https://arxiv.org/html/2611.09822v2)
- LLM-evolution campaigns are cheap (< $250 total; ~$20 runs) and open tooling exists (OpenEvolve, ShinkaEvolve, IBM qcode-discovery). — [arXiv 2606.25870](https://arxiv.org/html/2606.25870v1); [IBM Research blog](https://research.ibm.com/blog/ai-for-qec)

### Inferences (candidate projects, my assessment)
- Stim/sinter workflow benchmark: StabilizerBench covers stabilizer state-prep/optimisation/FT circuits, but I found no benchmark for the everyday QEC engineering loop (write a Stim memory experiment for a given code and noise model, build the detector error model, decode with PyMatching/BP-OSD, report a threshold). Exact, laptop-scale, automatically checkable.
- Run StabilizerBench, QuanBench+ and QuantumKatas with late-2026 models inside real agent harnesses (Claude Code, Gemini CLI) rather than bare API calls; report cost-normalised results. All three have open repos.
- Independent re-validation of QuanBench/QuanBench+ with a fixed harness (ORNL's is not yet public).
- With-versus-without ablation of Qiskit MCP servers / docs MCP / skills on QHE-Hard and the API-drift set: no such measurement was found.
- Agent eval on free-tier real hardware: task = "achieve fidelity/observable X on an IBM Open-plan backend within N shots", scoring transpilation, error-mitigation choice and budget use. The literature has zero QPU-executed code-generation evals.
- Non-Qiskit benchmarks with frontier models: CUDA-Q generation, Guppy/TKET, Pulser/Bloqade, Q#, PennyLane Catalyst.
- Verification tooling: mutation-based test-quality scoring and ZX/tableau/statevector equivalence oracles as an MCP tool, addressing the phase/ancilla blind spots.
- Small-scale replications of LLM-evolution QEC searches using OpenEvolve + Gemini/Claude on IBM's open qcode-discovery pipeline, or extending Lahiri-Marquardt FT-circuit search to other small codes, with exact verifiers.
- Once DeepMind's Lean library is released: independent re-checking of specs/baselines and porting small problems is a high-value, low-compute contribution.

### Gaps
- I could not confirm whether a Stim/sinter workflow benchmark already exists under another name; searches only surfaced StabilizerBench.
- Free-tier QPU limits (IBM Open plan minutes, others) were not verified in this session; check current terms before designing a hardware eval.
- Whether the ORNL "Quantum Arena" leaderboard is live was not verified.
