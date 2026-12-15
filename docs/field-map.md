# AI × Quantum Field Map

As of 4 December 2026 (research snapshot; the experiment and article lists were updated on 15 December 2026, the research sections were not). Generated from `report/data.js`; edit that file and run `node report/build.js`.

## Four findings

**The action moved to AI doing quantum research, with a machine as referee.** Three results in about six weeks (Harvard, Anthropic and QuEra in October, Google DeepMind on 23 November, Anthropic on 30 November) share one recipe: a frontier model proposes programs in a long loop and an automatic checker scores them. The checker is either a resource-counting simulator or the Lean proof assistant. The people who ran these say the checker is what made them work.

**Quantum for AI has no demonstrated win on ordinary data.** Every 2025 and 2026 result that holds up is either about quantum data, a contrived task, or a far-future fault-tolerant machine. Quantum kernels, quantum transformers, reservoir computing and the IonQ fine-tuning claim all lose or tie once the classical baseline is tuned with equal care. The useful work here for one person is running the controls that the papers skipped.

**One workbench is feasible, as one repo with two Python environments.** Python 3.12 is the only interpreter every package accepts. Qiskit, Stim, PyMatching, PennyLane and PyTorch share a core environment that runs on a laptop or in a Claude Code cloud session. CUDA-Q and GPU simulators need a second, Linux-only environment that lives on Colab. Claude Code drives both through the official Qiskit MCP servers and the Colab command line.

**The gap worth owning is independent refereeing.** The strongest results either keep their evaluator closed or have never been rerun with public models. Benchmarks for quantum coding are saturated or broken. Nobody publishes what these agent runs cost. A project that reruns claims with open evaluators, fair baselines and a cost ledger fits a laptop, two AI subscriptions, Colab units and ten free QPU minutes a month.

## Five threads worth pulling

- **A. Model proposes, referee disposes.** Build small open evaluators (reversible arithmetic, stabilizer circuits, code distance) and run Claude and Gemini in the same search loop. The frontier labs spent between 20 and 270 dollars per search run on the open examples. The unanswered question is how far public models get, and at what cost. Experiments: E1, E2, E7.
- **B. Agents as quantum engineers, measured properly.** The standard benchmark is 99 percent solved while fault-tolerant circuit generation sits at 17 percent. No published test checks whether MCP servers or skill packs help, and no code generation benchmark has ever executed on real hardware. Experiments: E3, E4, E11.
- **C. Decoders you can train and trust.** The best neural decoders are closed and need hundreds of GPU hours. The open small ones failed on real Google data in the only independent test, but that test never fine-tuned them. A fair small-scale study on public Willow data does not exist yet. Experiments: E5, E6.
- **D. Quantum machine learning, with the controls left in.** Several 2025 and 2026 claims are simulation only, under 27 qubits, with no code and weak baselines. Each is a one or two week replication that ends in a clear, publishable answer. Experiments: E8, E9, E10.
- **E. Reading the fine print on headline numbers.** Two papers report gains on the same arcsin routine of 32 times and 290 times, with different baselines and different cost definitions. Formal proofs now carry AI-written quantum theory, so the question becomes whether the proved statement matches the headline. Both are reading and arithmetic problems. Experiments: E2, E14.

## The research, in plain language

### AI that discovers quantum algorithms and circuits

_AI for quantum._ The headline thread of late 2026. A model writes programs, a checker scores them, and the loop runs for hours or days.

**[Discovering state-of-the-art quantum circuits with large language models](https://arxiv.org/abs/2610.22367)**  
Harvard, Anthropic, QuEra, Oct 2026. Evidence: simulation. Code: nothing released. Rerun: laptop. Read secondhand.  
Claude wrote complete Python programs that build the arithmetic building blocks of future quantum algorithms. An independent program checked each one for correctness and counted its cost. Seven of eight building blocks got cheaper, by factors from 4 to over 9,100.  
*The catch.* The 9,100 figure is one subroutine measured as gates times qubits, against a hand-built baseline. The press release leads with 39. No evaluator or code release was mentioned. One design took a single 53 hour run.  
[QuEra release](https://www.quera.com/press-releases/harvard-anthropic-and-quera-breakthrough-research-uniquely-shows-ai-can-reduce-the-resources-quantum-applications-need-significantly-accelerating-the-era-of-useful-quantum-computing) · [Per-subroutine table](https://quantumcomputingreport.com/harvard-anthropic-and-quera-use-llms-to-discover-quantum-circuits-with-up-to-9100x-lower-resource-costs/)

**[Discovering formally verified quantum programs with AI](https://arxiv.org/abs/2611.09822)**  
Google DeepMind, Google Quantum AI, Nov 2026. Evidence: machine-checked proof. Code: open. Rerun: laptop.  
Teams of Gemini agents wrote quantum programs together with machine-checked proofs that the programs are correct and cost what they claim. Reported savings run from 2.5 times on a drug-metabolism enzyme simulation to 290 times on an arcsin routine.  
*The catch.* Cost is logical qubits times T gates with no error-correction overhead, routing or layout. Agents exploited loopholes in the specifications that had to be patched, and one baseline was adjusted by the authors. The Lean library is now public, which makes this the best starting benchmark in the field.  
[DeepMind post](https://deepmind.google/blog/finding-faster-quantum-algorithms-with-agents-and-formal-verification/) · [Lean library](https://github.com/google-deepmind/formal-quantum-computation)

**[Quasi-polynomial quantum algorithms for integral and module lattices](https://quantumcomputingreport.com/anthropic-publishes-ai-discovered-quasi-polynomial-quantum-algorithm-for-structured-lattices/)**  
Anthropic, 30 Nov 2026. Evidence: machine-checked proof. Code: open. Rerun: laptop. Read secondhand.  
An internal Claude model produced a new quantum algorithm for the lattice problems behind the new post-quantum encryption standards, written up in over 500 pages with 132 main theorems stated in Lean 4.  
*The catch.* It is asymptotic only and slower than known attacks at every standardised key size. Anthropic and outside cryptographers say it is no practical threat. Experts note the classical half of the algorithm may have steps that can be trimmed. Treat this as a reading project, and make no security claims.  
[Aaronson's account](https://scottaaronson.blog/?p=10405) · [Lean files](https://github.com/anthropics/formal-math/tree/main/lattices)

**[Proof of the Aaronson-Ambainis conjecture](https://scottaaronson.blog/?p=10295)**  
Physical Superintelligence, with an internal Claude model, Nov 2026. Evidence: machine-checked proof. Code: partly open. Rerun: laptop. Read secondhand.  
A 2009 open problem in quantum complexity was proved by an AI system, with a Lean certificate. A five page human-written proof followed. The result rules out one narrow kind of quantum speedup.  
*The catch.* Aaronson says he cannot tell how much the proprietary harness contributed. It does not affect Shor's algorithm or quantum simulation, despite some coverage.  
[Human proof](https://arxiv.org/abs/2611.12795)

**[Agentic AI for discovering fault-tolerant quantum circuits](https://arxiv.org/abs/2611.18504)**  
Lahiri, Marquardt (Max Planck Erlangen), Nov 2026. Evidence: simulation. Code: partly open. Rerun: laptop.  
An LLM writes Python that builds error-protected circuits, calls the checker as a tool and keeps its own notes. It found a protected two-qubit gate at depth 16 where the earlier construction needed 84.  
*The catch.* Clifford circuits only. Some searches never converged, and stronger models set records far more often. Code availability was not confirmed.

**[Automating quantum circuit optimization with AI agents](https://arxiv.org/abs/2610.31352)**  
Phasecraft, Oct 2026. Evidence: simulation. Code: nothing released. Rerun: laptop.  
Claude-based coding agents first build and validate their own exact checker, then search for better encodings and layouts. They report 37 percent lower operator weight and 73 percent fewer SWAP gates on their test problems.  
*The catch.* Circuit depth got about three times worse, and there is no comparison against Qiskit or tket.

**[Automated near-term quantum algorithm discovery for molecular ground states](https://arxiv.org/abs/2603.26359)**  
Quantinuum, Hiverge, Mar 2026. Evidence: real hardware. Code: partly open. Rerun: out of reach.  
An LLM-driven evolution platform invented new trial circuits for small molecules and one was run on a Quantinuum trapped-ion machine.  
*The catch.* The molecules are tiny and easy classically. The platform is closed. The blog's orders-of-magnitude framing is stronger than the paper's own numbers.


### AI that designs error-correcting codes

_AI for quantum._ Same recipe, applied to the codes and factories a fault-tolerant machine needs. Cheap to run, and the open pipelines exist.

**[Can LLMs discover quantum error correction codes?](https://research.ibm.com/blog/ai-for-qec)**  
IBM Research, Jun 2026. Evidence: simulation. Code: open. Rerun: Colab.  
An open evolutionary search, with an LLM writing the mutations, turned up 465 new candidate codes in the family IBM plans to build its machines on.  
*The catch.* IBM later reported that a stricter check tightened 147 of 154 distance estimates, and the loosest was twelve times too generous. Fast proxies flatter the results. Fully open, so this is the natural one to rerun.  
[Paper](https://arxiv.org/abs/2606.02418) · [Code](https://github.com/qiskit-community/qcode-discovery) · [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve)

**[LLM discovery of quantum LDPC codes through structured concept evolution](https://arxiv.org/abs/2606.24808)**  
Liu, Marquardt (Max Planck Erlangen), Jun 2026. Evidence: simulation. Code: partly open. Rerun: Colab.  
An LLM mutates the programs that construct codes while a fixed evaluator scores them. It found record codes under 600 qubits for roughly 170 to 270 dollars of API spend per run.  
*The catch.* The most interesting finding is a warning: the code with the best paper parameters was not the one with the lowest error rate once circuits were simulated. Some distances are upper bounds only.

**[Symmetry and AI-assisted discovery of magic-state factories](https://arxiv.org/abs/2610.06535)**  
IBM, University of Maryland, Oct 2026. Evidence: simulation. Code: open. Rerun: Colab.  
Claude-based proposer and reviewer agents suggest structures, SAT solvers build the circuits and an independent verifier re-derives every number. The result is 564 new designs for the factories that make the costly ingredient of universal quantum computing.  
*The catch.* Acceptance probabilities and full implementation cost are left out, and there is no comparison with the newer cultivation approach.

**[Evolving quantum error-correcting encodings for molecular simulation](https://arxiv.org/abs/2606.25870)**  
qBraid, Jun 2026. Evidence: simulation. Code: nothing released. Rerun: out of reach.  
Using Google's AlphaEvolve and the open ShinkaEvolve, the team cut qubits for an error-detecting chemistry encoding by 38 percent, for under 250 dollars of total LLM spend.  
*The catch.* Popular posts credit Google. It is a qBraid result using Google's tool. Code is closed and the authors claim no circuit-level advantage.

**[Researcher-in-the-loop evolutionary discovery of entanglement-assisted code families](https://arxiv.org/abs/2610.41183)**  
Sogang, Ewha, Oct 2026. Evidence: machine-checked proof. Code: open. Rerun: laptop.  
Search by AlphaEvolve, a general construction and proof drafts by Claude, and three independent verifiers including Lean. It closes 54 gaps in the published tables of best known codes.  
*The catch.* Full replication needs Vertex AI access and the commercial Magma system. The open code is MIT licensed.  
[Code](https://github.com/LeGenAI/llm_guided_EAQECC_search/tree/arxiv-v1)

**[OmniQEC: an AI scientist for qLDPC code discovery](https://arxiv.org/abs/2607.25865)**  
Yan, Du, Hsieh and others, Jul 2026. Evidence: simulation. Code: nothing released. Rerun: out of reach. Read secondhand.  
An orchestrating LLM runs the whole pipeline from code generation to circuit-level evaluation and claims codes that beat IBM's reference codes at the same qubit budget.  
*The catch.* No code link was found. Given IBM's own experience with loose distance checks, this claim needs an independent circuit-level rerun before it is repeated.


### LLMs and agents that write quantum code

_AI for quantum._ Benchmarks, tooling and what the numbers do and do not show.

**[Benchmarking the Quantum Leap: auditing LLM evaluation for quantum code generation](https://arxiv.org/abs/2610.28678)**  
Oak Ridge National Laboratory, Oct 2026. Evidence: simulation. Code: nothing released. Rerun: laptop.  
An audit of five benchmark suites and 15 models. The standard Qiskit benchmark is saturated at 98.7 percent while the hard version tops out at 63.8 percent. One popular benchmark never actually ran its tests.  
*The catch.* After correcting for multiple comparisons, the gap between the top two models is not statistically significant on any suite. Much of the score variance came from the harness, such as a token cap that made one model return empty code 42 percent of the time. The audit's own code is promised on acceptance.

**[Qiskit QuantumKatas](https://arxiv.org/abs/2605.27210)**  
IBM Research, May 2026. Evidence: simulation. Code: open. Rerun: laptop.  
350 graded quantum programming tasks checked on a simulator. General frontier models score 75 to 83 percent. IBM's own Qiskit-tuned Granite models score 32 to 39 percent.  
*The catch.* The models tested are already a generation behind. This confirms that small fine-tuned quantum models have been overtaken by general ones.  
[Repo](https://github.com/qiskit-community/Qiskit-QuantumKatas/) · [Dataset](https://huggingface.co/datasets/Qiskit/Qiskit-QuantumKatas)

**[StabilizerBench](https://arxiv.org/abs/2604.21287)**  
University of Washington, Apr 2026. Evidence: simulation. Code: open. Rerun: laptop.  
192 error-correcting codes, three tasks, exact checking with Stim. Agents do well at preparing code states and poorly at making the circuits fault tolerant: the best model reaches 17 percent of the maximum score.  
*The catch.* Covers stabilizer circuits only. No benchmark yet tests the everyday loop of building a memory experiment, decoding it and reporting a threshold.  
[Repo](https://github.com/uw-math-ai/quantum-ai)

**[Revisiting quantum code generation: where should domain knowledge live?](https://arxiv.org/abs/2603.22184)**  
QCentroid, Mar 2026. Evidence: simulation. Code: nothing released. Rerun: laptop.  
Letting a model run its code, see the error and retry five times lifted Claude Opus 4.6 from 68.9 to 85.4 percent. Giving it retrieved documentation barely helped and sometimes hurt.  
*The catch.* No code released and the numbers are sensitive to settings. The practical lesson is that an execute-and-repair loop is worth more than fine-tuning or retrieval.

**[QuanBench+](https://arxiv.org/abs/2604.08570)**  
American University of Beirut, KAUST, Apr 2026. Evidence: simulation. Code: open. Rerun: laptop.  
The same 42 tasks in Qiskit, Cirq and PennyLane. Models score highest in Qiskit, lower in Cirq and lowest in PennyLane, a gap of 5 to 20 points.  
*The catch.* Only 42 tasks, a long-deprecated Qiskit version, and models two generations old. It may inherit the harness flaws ORNL found in its predecessor.  
[Repo](https://github.com/JawadKotaichh/quanbench-plus)

**[Benchmarking API drift in LLM-generated quantum code](https://arxiv.org/abs/2607.04072)**  
Khalifa University, Jul 2026. Evidence: simulation. Code: open. Rerun: laptop.  
Asks models to write code for a named Qiskit version, then runs it under that version. Every model scores 0.52 or lower when asked for Qiskit 1.3, because training data mixes incompatible versions.  
*The catch.* A short output cap and high temperature probably depress the scores. Version-pinned documentation is the obvious fix and is testable.  
[Repo](https://github.com/arasyi/quantum-api-drift)

**[When does fine-tuning beat prompting for Qiskit to CUDA-Q translation?](https://arxiv.org/abs/2611.29793)**  
Red Hat, Nov 2026. Evidence: simulation. Code: open. Rerun: Colab.  
Small models translate toy Qiskit programs to NVIDIA's CUDA-Q at 83 to 92 percent. On 27 real benchmark kernels every model scored zero while a plain deterministic converter scored 100.  
*The catch.* No frontier models were tested, which is the obvious follow-up. Trained on one Colab-class GPU.  
[Repo](https://github.com/anapaulaappel/qiskit-to-cudaq)

**[QTestBench: can LLMs write tests for quantum code?](https://arxiv.org/abs/2610.13811)**  
NYU Abu Dhabi, Oct 2026. Evidence: simulation. Code: nothing released. Rerun: laptop.  
Tests written by LLMs nearly always run, but they rarely tell correct quantum code from incorrect code. The best score for telling them apart was 0.34 on Qiskit tasks.  
*The catch.* Abstract only was read. The implication matters for any agent workflow: an agent grading its own quantum code is not yet a safe check.

**[Qiskit MCP servers and Qiskit agent skills](https://github.com/Qiskit/mcp-servers)**  
IBM, 2026. Evidence: vendor claim. Code: open. Rerun: laptop.  
Open tools that let a coding agent build and transpile circuits, search version-correct docs and submit jobs to IBM hardware, plus packaged instructions for tasks such as choosing error mitigation.  
*The catch.* IBM has published no measurement of whether these improve an agent's success rate. IBM's separate Qiskit Code Assistant was discontinued in 2026.  
[Docs](https://quantum.cloud.ibm.com/docs/guides/qiskit-mcp-servers) · [Skills](https://github.com/Qiskit/skills)

**[Reimagining computational quantum research with AI scientists (OmniQ)](https://arxiv.org/abs/2611.02833)**  
Nanyang Technological University, Nov 2026. Evidence: simulation. Code: partly open. Rerun: laptop.  
About 60 published computational quantum papers were turned into reproduction tasks. Claude Code reportedly reproduced about 93 percent, and 18 of the 60 source papers had reproducibility problems of their own.  
*The catch.* The paper has internal inconsistencies in task counts and model names. The harness mattered as much as the model.


### Neural decoders for error correction

_AI for quantum._ A decoder reads the error signals from a quantum chip and guesses what went wrong, fast enough to keep up with the hardware.

**[AlphaQubit 2: a scalable and real-time neural decoder](https://arxiv.org/abs/2512.07737)**  
Google DeepMind, Google Quantum AI, Dec 2025, revised Mar 2026. Evidence: simulation. Code: nothing released. Rerun: out of reach.  
A neural network that decodes two families of error-correcting codes at near-optimal accuracy, and fast enough for real time at moderate sizes on Google's own accelerator chips.  
*The catch.* Trained on two to three billion samples. Hardware evidence is a replay of 2024 Willow data, not a new run. Near-optimal at large sizes is relative to an extrapolated reference. No code or weights.

**[Scalable neural decoders for practical fault-tolerant quantum computation (Cascade)](https://arxiv.org/abs/2604.08358)**  
Harvard, Apr 2026. Evidence: simulation. Code: nothing released. Rerun: out of reach.  
A convolutional network that decodes IBM's planned code family about 17 times more accurately than IBM's own fast decoder, and matches the best slow decoder.  
*The catch.* The 4,000 times headline is against a weak baseline. On the standard surface code the gain over good matching is modest. Roughly 100 to 200 high-end GPU hours to train, and nothing is released. An open small version does not exist.

**[Efficient foundation decoders for fault-tolerant quantum computing](https://arxiv.org/abs/2606.27119)**  
Nanyang Technological University, Jun 2026. Evidence: simulation. Code: open. Rerun: Colab.  
A decoder trained at small size is used to initialise larger ones, which then need only hundreds of training steps instead of starting from scratch. The authors say everything is released.  
*The catch.* Only about 15 percent better than tuned matching at the largest size. Whether the released checkpoints really fine-tune on one GPU was not checked, and is the first thing to test.  
[Project page](https://grahamyan.github.io/ntu-decoder)

**[NVIDIA Ising decoding models](https://github.com/NVIDIA/ising-decoding)**  
NVIDIA, Apr 2026. Evidence: simulation. Code: partly open. Rerun: Colab.  
Small networks, about one to two million parameters, that clean up error signals before a conventional matching decoder finishes the job. They make the combination 1.1 to 1.5 times more accurate and about 2.5 times faster.  
*The catch.* Training code is open but the weights sit behind an access request. The full recipe recommends eight GPUs.  
[NVIDIA post](https://developer.nvidia.com/blog/nvidia-ising-introduces-ai-powered-workflows-to-build-fault-tolerant-quantum-systems)

**[A sim-to-real study of surface-code decoder benchmarking](https://arxiv.org/abs/2609.04557)**  
Purdue, Columbia, Sep 2026. Evidence: real hardware. Code: open. Rerun: Colab.  
The only independent test of open decoders on Google's real Willow data. NVIDIA's models got worse as the code got bigger and lost badly to plain matching. Rankings from the usual simulated noise only weakly predicted rankings on hardware.  
*The catch.* The NVIDIA models were used outside the sizes they were trained for and were not fine-tuned. That is exactly the experiment left to do.  
[Repo](https://github.com/ShayManor/Sim2Real-Decoder-Benchmark) · [Willow data](https://zenodo.org/records/13273331)

**[qec-neural-decoders: a controlled hobby-scale replication](https://github.com/robertolocatelli81-dev/qec-neural-decoders)**  
Independent (GitHub), 2026. Evidence: simulation. Code: open. Rerun: laptop.  
A careful laptop-scale study. A simple network roughly ties matching at the smallest code size and fails at the next size up. Its apparent wins on correlated noise came partly from how the matching baseline was configured.  
*The catch.* The best template found for honest small-scale method: same held-out shots, paired statistics, a shuffled-label control.


### Agents that calibrate hardware and run labs

_AI for quantum._ The area with the most real-hardware evidence. Humans stayed in the loop in every case.

**[Reinforcement learning control of quantum error correction](https://arxiv.org/abs/2511.08493)**  
Google Quantum AI, Nov 2025. Evidence: real hardware. Code: partly open. Rerun: laptop.  
While the Willow chip runs error correction, a learning agent tunes about 1,600 control settings using the error signals themselves as feedback. Logical errors drop a further 20 percent beyond expert calibration and the chip holds steady against drift.  
*The catch.* The most rigorous hardware result in this area. Data is public, code is not. Two sources quote different final error rates.  
[Data](https://doi.org/10.5281/zenodo.17566522)

**[Vibe Calibration: autonomous bring-up of a 112-qubit processor](https://arxiv.org/abs/2606.22376)**  
Xu, Yu and others, Jun 2026. Evidence: real hardware. Code: nothing released. Rerun: out of reach.  
A language agent that orchestrates pre-written calibration routines brought 108 of 112 qubits into working order in 4.7 hours, four to five times faster than by hand.  
*The catch.* Abstract only was read. Gate quality numbers and the model used were not found. The agent is a planner over fixed routines.

**[Agent-based autonomous calibration of a neutral-atom processor](https://arxiv.org/abs/2611.36787)**  
BAQIS, Tsinghua, Nov 2026. Evidence: real hardware. Code: nothing released. Rerun: out of reach.  
An agent running in the Claude Code harness with open-weight models maintained an atom-array quantum processor for 90 days and over 850 sessions, from laser alignment to gate tuning.  
*The catch.* The authors call it a feasibility demonstration with no controlled comparison. Safety limits were enforced outside the model.

**[Lowering the implementation barrier of neutral-atom computing with agentic workflows](https://arxiv.org/abs/2607.25834)**  
Pasqal, Jul 2026. Evidence: real hardware. Code: nothing released. Rerun: laptop.  
Six Claude Code skills take a physics paper to a pulse sequence, an emulation and a run on Pasqal hardware with up to 100 atoms. The agent judged 49 percent of 526 papers as runnable on current machines.  
*The catch.* Human experts caught two errors of scientific judgement. Skills were not released, but the emulation half uses open tools.

**[HERA: an agent for cryogenic device measurement](https://arxiv.org/abs/2610.39074)**  
SLAC, Stanford, Oct 2026. Evidence: real hardware. Code: open. Rerun: out of reach.  
The best documented open study of an agent running a physics lab. In a blinded trial its conclusions matched an expert's sealed answers.  
*The catch.* It first wrongly concluded a sample had no superconductivity because it did not search the full range. Removing its curated reference library made it wrong. Quantum materials, not quantum computing.  
[Data and harness](https://github.com/sharpelab/hera-paper-data)

**[Codex runs calibration on a six-qubit chip](https://cdn.openai.com/pdf/case-study-agentic-calibration-of-superconducting-qubits.pdf)**  
OpenAI, MIT, Sep 2026. Evidence: vendor claim. Code: nothing released. Rerun: out of reach. Read secondhand.  
A coding agent connected to lab software ran, analysed and refined calibration on an uncalibrated chip over runs lasting hours.  
*The catch.* No accuracy or speed numbers are given, and the agent struggled with weak signals.

**[QCalEval and Ising Calibration](https://arxiv.org/abs/2604.25884)**  
NVIDIA, Apr 2026. Evidence: vendor claim. Code: open. Rerun: Colab.  
A benchmark of 243 calibration plots for models to interpret. NVIDIA's specialised 35 billion parameter model scores 74.7 against 72.3 for Gemini 3.1 Pro and 67.8 for Claude Opus 4.6.  
*The catch.* The benchmark was built and scored by the vendor of the winning model, and the margin over general models is small. An independent rerun with current models is cheap.  
[Weights](https://huggingface.co/nvidia/Ising-Calibration-1-35B-A3B) · [Agent blueprint](https://github.com/NVIDIA/Quantum-Calibration-Agent-Blueprint/)


### AI for compiling circuits

_AI for quantum._ Turning an abstract circuit into one a specific chip can run, with fewer gates.

**[IBM AI transpiler passes, now running locally](https://quantum.cloud.ibm.com/docs/en/api/qiskit-ibm-transpiler/release-notes)**  
IBM, Mar 2026. Evidence: vendor claim. Code: open. Rerun: laptop.  
IBM's learned routines for routing and re-synthesising circuits used to need its cloud service. They now download and run on your own machine.  
*The catch.* The release notes give no performance numbers, and few outside papers compare against them alongside tket on a standard suite.

**[AlphaClifford](https://arxiv.org/abs/2608.18946)**  
University of Udine, Aug 2026. Evidence: simulation. Code: nothing released. Rerun: laptop.  
A game-playing style search for building one important class of circuits with fewer total gates.  
*The catch.* Total gates fall, but the count of two-qubit gates, the kind that matters most on hardware, is no better than Qiskit's built-in heuristic. Always check which metric a paper optimised.


### Quantum for AI: what the theory allows

_Quantum for AI._ The ground rules. Read these before believing any quantum machine learning headline.

**[Does provable absence of barren plateaus imply classical simulability?](https://arxiv.org/abs/2312.09121)**  
Cerezo and others (Los Alamos), 2023, published 2025. Evidence: theory. Code: open. Rerun: laptop.  
Trainable quantum neural networks avoid the vanishing-gradient problem by staying inside a small corner of the space of quantum states. That same smallness lets a classical computer simulate them. In short: if you can prove it trains, you can probably simulate it.  
*The catch.* No counterexample has appeared through 2026. The live loopholes are warm starts found classically, sampling tasks, and models that happen to train with no guarantee.

**[A primer on quantum machine learning](https://arxiv.org/abs/2511.15969)**  
Chang, Cerezo (Los Alamos), Nov 2025. Evidence: theory. Code: open. Rerun: laptop.  
The best single orientation. It says variational quantum learning is mostly heuristic, proven advantages exist only for contrived tasks, and learning from quantum data is the one clear success.  
*The catch.* Its reporting checklist (state data access, tune baselines equally, repeat seeds) is the standard to hold every experiment here to.

**[Exponential quantum advantage in processing massive classical data](https://arxiv.org/abs/2604.07639)**  
Google Quantum AI, Caltech, Apr 2026. Evidence: theory. Code: open. Rerun: Colab.  
A small fault-tolerant quantum computer reading a stream of classical data could match classifiers that need exponentially more classical memory. The advantage is in memory, not time, and holds even if quantum computers offer no speedup.  
*The catch.* An independent look found the circuits for a toy problem already need about a million gates, and that the practical offline version loses the memory advantage. No classical streaming baseline has been run at matching sizes.  
[Independent assessment](https://arxiv.org/abs/2609.13549) · [Code](https://github.com/haimengzhao/quantum-oracle-sketching)

**[The quartic gap between quantum and dequantized algorithms is tight](https://arxiv.org/abs/2610.42069)**  
JPMorganChase, Oct 2026. Evidence: theory. Code: open. Rerun: out of reach.  
For linear algebra tasks such as regression, the once-claimed exponential quantum speedup shrank to a fourth-power one after classical algorithms caught up. This paper proves it shrinks no further in the worst case.  
*The catch.* Worst case only, and it ignores the cost of building quantum memory. Whether a fourth-power gain survives error-correction overhead is open.

**[Mind the gaps: the fraught road to quantum advantage](https://arxiv.org/abs/2510.19928)**  
Eisert, Preskill, Oct 2025. Evidence: theory. Code: open. Rerun: laptop.  
Two senior figures survey every route to advantage. On machine learning: unproven for practical tasks, with data loading and unstructured real data as the obstacles.  
*The catch.* Calls Google's generative advantage models highly contrived.

**[Quantum information supremacy](https://arxiv.org/abs/2509.07255)**  
Kretschmer, Aaronson, Quantinuum, Sep 2025. Evidence: real hardware. Code: partly open. Rerun: laptop.  
Twelve qubits carried out a task that any classical system needs at least 62 bits of memory to match. Unlike other advantage claims, this rests on no unproven assumption.  
*The catch.* It is a communication task and not a learning speedup. It is the cleanest evidence that quantum memory is a real resource.

**[Better than classical? The subtle art of benchmarking quantum machine learning models](https://arxiv.org/abs/2403.07059)**  
Bowles, Ahmed, Schuld (Xanadu), Mar 2024. Evidence: simulation. Code: open. Rerun: laptop.  
Twelve popular quantum models on 160 datasets. Off-the-shelf classical models generally win, and removing the entanglement often makes the quantum model no worse.  
*The catch.* Older, but it still describes the field, and its open benchmark package is the template for every replication below.


### Quantum for AI: specific claims, tested

_Quantum for AI._ Named results and what happened when someone checked.

**[Quantum large language model fine-tuning](https://arxiv.org/abs/2504.08732)**  
IonQ, Apr 2025. Evidence: simulation. Code: nothing released. Rerun: laptop.  
A small simulated quantum circuit replaces the last layer of a sentence classifier and is reported at 92.7 percent against 89.6 for the best classical alternative.  
*The catch.* No quantum hardware was used. The headline compares against the weakest baseline. Against ordinary small neural heads the gap is about 1.3 points, on 77 validation examples, with no repeated seeds or error bars. The cleanest replication target on this list.

**[Spectral anatomy of quantum Gaussian process kernels](https://arxiv.org/abs/2605.30952)**  
RIKEN, May 2026. Evidence: real hardware. Code: partly open. Rerun: laptop.  
Measured on IBM hardware at 4 to 6 qubits. Quantum and classical similarity measures fall on the same curve when you plot performance against one simple property of the similarity matrix.  
*The catch.* The authors disclaim any advantage. If that one property governs performance, the quantum device is an expensive way to pick a point a classical kernel can also reach.

**[Support vector machine with a scalable quantum kernel](https://arxiv.org/abs/2605.31449)**  
Fraunhofer IAF, Jun 2026. Evidence: simulation. Code: nothing released. Rerun: Colab.  
Proposes a fix for the way quantum similarity measures collapse to useless values as qubits are added.  
*The catch.* On handwritten digits the standard classical kernel still wins. The method wins only on data the authors generated from a quantum circuit. The fix is classical post-processing, so it may be simulable.

**[Quantum features for bond trading](https://arxiv.org/abs/2509.17715)**  
HSBC, IBM, Sep 2025. Evidence: real hardware. Code: nothing released. Rerun: out of reach. Read secondhand.  
Data passed through an IBM quantum processor reportedly improved a trading prediction model by up to 34 percent.  
*The catch.* The improvement appeared only on noisy hardware and vanished in noiseless simulation, which Aaronson called all but an admission that it is not a quantum effect. No classical random-feature control was published.  
[Aaronson](https://scottaaronson.blog/?p=9170)

**[Generative quantum advantage](https://arxiv.org/abs/2509.09033)**  
Google Quantum AI, Sep 2025. Evidence: real hardware. Code: nothing released. Rerun: out of reach.  
A 68-qubit experiment with generative models that train efficiently and produce distributions believed to be out of classical reach.  
*The catch.* No technical rebuttal was found. The standing criticism is that the task was engineered to be hard and has no known use.

**[Train on classical, deploy on quantum](https://arxiv.org/abs/2503.02934)**  
Xanadu, Mar 2025. Evidence: simulation. Code: open. Rerun: laptop.  
The most candid near-term proposal. Train a generative model entirely on a classical computer, at up to 1,000 qubits, and use quantum hardware only to draw samples, which is the part believed to be hard.  
*The catch.* The quantities that can be trained classically are also the ones simple classical models fit well.

**[An IQP Born machine for calorimeter images at 64 qubits](https://arxiv.org/abs/2605.27735)**  
DESY, CERN, 2026. Evidence: real hardware. Code: open. Rerun: Colab.  
The Xanadu idea applied to particle-physics detector data and run on an IBM chip.  
*The catch.* A Gaussian copula, a textbook statistical model, beats it on the reported metric at negligible cost. The authors say so and note the deployed circuit is exactly simulable.  
[Code](https://github.com/jamalslim/ciqp-moiqp)

**[Approximate sampling from decoded quantum interferometry via MCMC](https://arxiv.org/abs/2607.28120)**  
IBM, Freie Universität Berlin, Jul 2026. Evidence: simulation. Code: partly open. Rerun: Colab.  
Decoded quantum interferometry was the most serious new quantum optimisation algorithm of 2024 and 2025. This paper shows a classical random-walk method matches its solution quality on the tested problems.  
*The catch.* The classical runtime still grows exponentially, slowly. The authors say this complicates the advantage claim without refuting it.

**[Does quantum reservoir computing still win against tuned baselines?](https://arxiv.org/abs/2607.09905)**  
Pandey (Texas A&M), Jul 2026. Evidence: simulation. Code: open. Rerun: laptop.  
When the classical baselines are tuned as carefully as the quantum model, the quantum reservoir loses to a classical echo-state network and to a plain polynomial fit.  
*The catch.* Single author, small noiseless simulations. A model of how to scope a negative result narrowly.  
[Repo](https://github.com/pandey-tushar/Quantum_Chaos_solver)

**[Do quantum transformers help?](https://arxiv.org/abs/2604.23931)**  
Chen, Kuo, Apr 2026. Evidence: simulation. Code: nothing released. Rerun: laptop.  
Four quantum neural architectures on standard tabular datasets. Gradient-boosted trees beat all of them, and removing the quantum attention improved one score from 0.705 to 0.851.  
*The catch.* The paper's abstract claims more than its own tables support.

**[Higher-order token interactions via quantum attention](https://arxiv.org/abs/2606.11673)**  
RIKEN, Jun 2026. Evidence: simulation. Code: nothing released. Rerun: laptop.  
Argues a quantum attention layer can represent relationships among three or more tokens that a single classical attention layer cannot, and shows it on hidden-parity puzzles at 12 qubits.  
*The catch.* The tasks are chosen to match what the circuit does naturally. The version that provably trains is not the version benchmarked. No classical model with explicit higher-order features was tried.

**[IBM's July 2026 advantage claims and the Quantum Advantage Tracker](https://www.ibm.com/quantum/blog/quantum-advantage)**  
IBM, UChicago, Qedma, Algorithmiq, Jul 2026. Evidence: real hardware. Code: partly open. Rerun: out of reach.  
Three experiments at 56 to 74 qubits where leading classical simulation methods disagree with one another. IBM put them on a public tracker and invited challenges.  
*The catch.* None involves machine learning. Claims of this style have usually been matched classically within 6 to 18 months.  
[Tracker](https://quantum-advantage-tracker.github.io)

## One workbench

Yes. A single repository with a shared core environment covers circuits, error correction, quantum machine learning and agent automation. GPU simulation and CUDA-Q need a second environment that only runs on Linux with an NVIDIA card, which in practice means Colab. A handful of packages with conflicting pins get throwaway environments per experiment.

### Architecture, top to bottom

- **Direction:** You; Claude Code as driver; Gemini CLI as second model and reviewer
- **Tools:** Qiskit MCP: circuits, docs, hardware; Qiskit skills; Project skills; Colab command line
- **Referees:** Circuit equivalence; Stabilizer and fault checks; Gate and qubit counter; Code distance; Paired statistics and null controls; Tuned classical baselines
- **Compute:** Core environment: laptop or cloud session; GPU environment: Colab; Hardware: IBM, IQM, Quantum Inspire behind a budget guard
- **Record:** Cost ledger: tokens, dollars, Colab units, QPU seconds; Results as data files; Notebooks; Jupyter Book site; GitHub

### Core environment

- **Python 3.12 with uv.** The only interpreter inside every package's supported range. uv gives locked, reproducible environments and is preinstalled in Claude Code cloud sessions.
- **Qiskit 2.6, Aer, IBM Runtime.** The best supported framework by every model, the only one with official agent tooling, and the route to free hardware.
- **Stim, Sinter, PyMatching, ldpc, Tesseract.** The standard open toolchain for error-correction experiments. Stabilizer simulation scales to thousands of qubits on a laptop.
- **PennyLane with Lightning.** For quantum machine learning replications, since most target papers use it. The stable release lags (0.45 from June 2026).
- **PyTorch, scikit-learn, JAX.** Neural decoders and the classical baselines that every quantum machine learning claim must be measured against.
- **quimb, PyZX, qiskit-ibm-transpiler.** Tensor-network simulation, circuit rewriting, and IBM's local AI transpiler passes.

### GPU environment

- **CUDA-Q 0.17 and CUDA-Q QEC.** NVIDIA's stack for GPU simulation and decoding. Its cuQuantum pin conflicts with Aer's GPU build, so it cannot share the core environment. Whether it installs on Colab today is unverified and is the first thing to test.
- **Colab via google-colab-cli.** A headless command line that lets Claude Code start a GPU runtime, run a script and shut it down. Idle runtimes keep burning units, so every job must stop its own runtime.

### Agents and tools

- **Claude Code.** The driver. Runs in the repo locally or in a cloud session (4 CPUs, 16 GB, no GPU), which holds about 29 qubits of full simulation and all stabilizer work.
- **Qiskit MCP servers.** Official and Apache licensed: circuits and transpiling, version-correct documentation search, and IBM hardware job submission.
- **Qiskit agent skills.** IBM's packaged instructions, installable into Claude Code. Worth measuring before trusting.
- **Project skills.** Ours to write: a Stim memory-experiment recipe, a fair-baseline checklist, and a hardware budget guard.
- **Gemini CLI.** 2,000 requests a day on Ultra. The second model under test in every comparison, and an independent reviewer of Claude's work.

### Kept out of the core

- Mitiq, Catalyst, Guppy, the IQM client and the qBraid extras each pin older or conflicting versions of Qiskit, Cirq, JAX or pydantic. Install them in a per-experiment environment only when needed.
- Cirq is worth reading but not standardising on. Models write it less reliably and there is no agent tooling.
- The Qiskit to QIR bridge is stale and does not support Qiskit 2.

### House rules

- Every experiment has a referee that does not depend on the model being tested.
- Every quantum result ships with a tuned classical baseline, repeated seeds and a shuffled-label or ablated control.
- No method is reported as failing until the harness has shown it working somewhere (a positive control): its published number, its own training distribution, or a fit to the training set that carries over to held-out data.
- Every run writes its cost to the ledger. Published results include it.
- No agent submits to hardware without passing the budget guard. No pay-as-you-go instance is attached by default.
- Model-written tests are never the only check on model-written quantum code.

### What each machine is for

| Where | Good for | Cost |
|---|---|---|
| Laptop or Claude Code cloud session | Full simulation to about 29 qubits. Stabilizer circuits to thousands. All classical baselines. | Free |
| Colab T4 or L4 | Full simulation to 29 to 31 qubits. Small decoder training at 10 to 100 million shots. | About 1 to 2 units an hour |
| Colab 96 GB Blackwell runtime | Full simulation to about 35 qubits. Large open models such as the 35 billion parameter calibration model. | About 10 units an hour |
| IBM Quantum Open Plan | Real 156-qubit Heron hardware (ibm_kingston). 10 minutes every 28 days, plus a one-time 180 minutes over a year once you have used 20. | Free |
| IQM Resonance, Quantum Inspire | IQM gives up to 30 credits a month. Quantum Inspire offers its 17-qubit Tuna chip free. | Free |
| Amazon Braket | No free hardware. About 73 cents per 1,000 shots on the cheapest device, 80 dollars on IonQ Forte. | Pay per shot |

Google AI Ultra comes in two tiers. Google's plan table lists 1,000 Colab units and 40 dollars of Cloud credit a month on the 99.99 dollar tier, and 2,000 units and 100 dollars on the 199.99 dollar tier. One secondary source disagrees on the units, so check your own account. Either tier covers every experiment below.

### Repository layout

```
quantum/
  pyproject.toml         core environment, Python 3.12, locked with uv
  envs/gpu/              CUDA-Q and cuQuantum, built on Colab
  envs/<experiment>/     throwaway environments for conflicting packages
  qwb/                   the workbench library
    referees/            equivalence, stabilizer checks, resource counts, distance, statistics
    ledger.py            tokens, dollars, Colab units, QPU seconds per run
    qpu.py               hardware submission behind a hard budget guard
    colab.py             start, run, stop
  experiments/e01-.../   one folder each: README, config, code, results
  .claude/skills/        stim-memory, fair-baseline, qpu-guard
  .mcp.json              Qiskit MCP servers
  book/                  Jupyter Book 2 site: articles and notebooks
  research/              source notes behind this report
```

## Starter experiments

Start with E3, E5 and E1. E3 tests the workbench's own tooling and produces numbers within days. E5 builds the error-correction harness that E4, E6 and E7 reuse. E1 builds the referee pattern that defines the project. E8 is the quickest route to a finished, publishable quantum machine learning result.

### E1. Referee kit: can public models discover cheaper arithmetic circuits?

Thread A · start here

- **Goal.** Build an open evaluator for two or three small reversible subroutines (an adder, a comparator, low-precision arcsin) that checks correctness exhaustively and counts Toffoli gates and qubits. Run Claude and Gemini in the same propose-and-score loop and compare against textbook constructions.
- **Stack.** Core environment. Qiskit for circuits, a small classical reversible simulator, OpenEvolve or a plain loop driven from Claude Code and Gemini CLI.
- **Compute.** Laptop or cloud session. The evaluator is classical. The limit is subscription rate limits for long loops, so budget a few API dollars as a fallback.
- **Publishes.** The evaluator as a package, a results table of cost against model and token spend, and the first article with real cost numbers for this kind of search.

### E2. One arcsin, two numbers: reconciling 32 times and 290 times

Thread E

- **Goal.** Put the Harvard and DeepMind arcsin results on one cost metric with one baseline, and state what each headline number does and does not include.
- **Stack.** Reading, arithmetic, and the DeepMind Lean library to confirm what was proved. Lean 4 basics.
- **Compute.** None beyond a laptop.
- **Publishes.** An explainer with a single comparison table. Nobody in the trade press has done this.

### E3. Do MCP servers and skills make agents better at Qiskit?

Thread B · start here

- **Goal.** A with-and-without test that IBM has not published. Run Claude Code and Gemini CLI on Qiskit HumanEval Hard, a QuantumKatas sample and the API-drift set in four setups: bare, with the docs server, with Qiskit skills, and with an execute-and-repair loop.
- **Stack.** Core environment, Qiskit MCP servers, Qiskit skills, the three open benchmark repos, headless agent runs.
- **Compute.** Laptop or cloud session. Simulator checks only. A few hundred agent runs per setup.
- **Publishes.** A pass-rate table with confidence intervals and cost per solved task, plus the harness. Sets up the workbench's own tooling choices with evidence.

### E4. A Stim workflow benchmark for agents

Thread B

- **Goal.** Fill the gap StabilizerBench leaves: 30 to 50 tasks covering the daily loop of error-correction engineering. Write a memory experiment for a given code and noise model, build the error model, decode it and report a threshold, all checked numerically.
- **Stack.** Core environment. Stim, Sinter, PyMatching, ldpc. Tasks generated with reference solutions and tolerance-based checks.
- **Compute.** Laptop. Stabilizer simulation is cheap.
- **Publishes.** An open benchmark repo with a leaderboard for current Claude and Gemini models. A candidate for the Unitary Foundation's AutoQEC ecosystem.

### E5. The honest small decoder

Thread C · start here

- **Goal.** Train a small convolutional pre-decoder plus matching at code distances 3, 5 and 7 and compare it fairly against plain matching, correlated matching, belief matching and Tesseract, on identical held-out shots with paired tests and a shuffled-label control.
- **Stack.** Core environment for data and baselines, PyTorch for the model. Stim with realistic circuit noise in both bases.
- **Compute.** Colab T4 or L4, 10 to 100 million shots, tens of GPU hours. Distance 11 and above is out of reach.
- **Publishes.** A reproducible notebook, a results table that includes shots and GPU hours needed, and an article on what a small decoder can and cannot do.

### E6. Fine-tuning open decoders on real Willow data

Thread C

- **Goal.** The experiment the only independent benchmark left undone. Take the open small models and measure them on Google's public Willow data before and after fine-tuning on a held-out split.
- **Stack.** E5's harness, the Purdue and Columbia benchmark repo, NVIDIA's training code, the NTU checkpoints if they are really available, Zenodo data (5.7 GB for the main set).
- **Compute.** Colab L4 or A100. The gated NVIDIA weights and the NTU release are the main risks.
- **Publishes.** A short paper-style note with a clear answer to whether fine-tuning rescues learned decoders on hardware data.

### E7. Rerun IBM's code discovery with a different model and a stricter check

Thread A

- **Goal.** Run IBM's open pipeline with Claude and Gemini as the proposing model at small sizes. Verify distances exactly and score candidates by simulated circuit-level error rate, since two papers found that fast proxies mislead.
- **Stack.** qiskit-community/qcode-discovery, OpenEvolve, Stim, ldpc, an integer-programming solver for exact distance.
- **Compute.** Colab CPU and GPU. Published runs cost 170 to 270 dollars in API calls and about 40 GPU hours; scale down to codes under 150 qubits.
- **Publishes.** A comparison of proposing models, a list of verified codes, and a measured account of how much the fast distance proxy overstates.

### E8. Replicating the IonQ language-model head

Thread D

- **Goal.** Rebuild the 10 to 18 qubit circuit head on the public sentence model and dataset. Compare it with logistic regression, a support vector classifier and small neural heads tuned on the same budget, with at least 20 seeds, plus a version with the entanglement removed.
- **Stack.** Core environment. PennyLane or TorchQuantum, Hugging Face SetFit, scikit-learn.
- **Compute.** Laptop or one Colab GPU. One to two weeks.
- **Publishes.** A replication note with error bars. The likely finding is a gap within noise, which is a clean and citable result.

### E9. Watching a quantum kernel collapse, on a simulator and on a real chip

Thread D

- **Goal.** Show how quantum similarity values concentrate as qubits are added, implement the proposed Hamming-weight fix, test whether a tuned classical kernel or a cheap classical approximation matches it, and measure small similarity matrices on IBM hardware.
- **Stack.** Core environment. PennyLane or Qiskit, scikit-learn, quimb for the classical approximation, IBM Runtime.
- **Compute.** Laptop to 20 qubits, Colab for 27. The hardware part needs a few minutes of the free IBM allowance for 4 to 6 qubits.
- **Publishes.** A visual explainer with interactive plots and the first workbench result that touches real hardware.

### E10. Copula against Born machine

Thread D

- **Goal.** Using the open code from the calorimeter paper, extend the classical baselines (copulas, a small autoregressive model, a small diffusion model) and add higher-order metrics, to test whether the quantum model captures anything the baselines miss.
- **Stack.** The ciqp-moiqp and IQPopt repos in a per-experiment environment (JAX), scikit-learn, PyTorch.
- **Compute.** Laptop or Colab T4. Training is classical by design.
- **Publishes.** A fair-baseline study of the most candid near-term generative proposal.

### E11. An agent, ten QPU minutes and a target

Thread B

- **Goal.** The first code-generation test executed on real hardware. Give an agent a target, such as a 12-qubit GHZ state above a fidelity threshold or an observable within a tolerance, and a hard cap on QPU seconds. Score its choices of layout, transpilation and error mitigation.
- **Stack.** Core environment, the Qiskit Runtime MCP server behind the budget guard, Qiskit skills, noisy simulation with Aer for rehearsal.
- **Compute.** Noisy simulation locally, then the IBM Open Plan allowance on ibm_kingston. Apply for the extra 180 minutes once 20 have been used.
- **Publishes.** A hardware-grounded benchmark design and a frank account of what ten free minutes can and cannot show.

### E12. IBM's AI transpiler against Qiskit, tket and BQSKit

Thread B

- **Goal.** An independent benchmark of the now-local AI passes on a public circuit suite, reporting two-qubit gate count, depth and wall time together, since published results tend to report whichever one improved.
- **Stack.** Core environment for Qiskit and the AI passes. tket in its own environment if pins conflict.
- **Compute.** Laptop.
- **Publishes.** A benchmark table and plots that IBM's release notes do not provide.

### E13. Reading calibration plots: general models against the specialist

Thread B · stretch

- **Goal.** Rerun NVIDIA's QCalEval with current Claude and Gemini models and, compute permitting, the open Ising Calibration model, scored by someone who does not sell any of them.
- **Stack.** QCalEval data, Claude and Gemini with image input, the 35 billion parameter open model on a large Colab runtime.
- **Compute.** The API side is cheap. The open model needs the 96 GB runtime.
- **Publishes.** An independent answer to whether a specialised quantum model is needed.

### E14. What did the proof assistant actually prove?

Thread E · stretch

- **Goal.** Start with the five page human proof of the Aaronson-Ambainis conjecture as an explainer. Then map a handful of the formal theorem statements in the DeepMind and Anthropic libraries to the claims in the papers.
- **Stack.** Lean 4, the two public libraries, an LLM as reading assistant.
- **Compute.** Laptop.
- **Publishes.** A plain-language audit. Exposition and statement checking only, with no security claims.

## Articles to write

1. **The referee is the scarce part.** The opening piece and the field map. How AI research on quantum computing came to depend on automatic checkers, what the three results of autumn 2026 have in common, and why independent refereeing is the work this project takes on. Draws on: This report.
2. **One workbench, two environments.** How the workbench is built: why Python 3.12, which packages share an environment and which cannot, how an agent reaches a GPU and a quantum computer, and what the whole thing costs each month. Ends with a working repo readers can clone. Draws on: The stack section, E3.
3. **What does 290 times cheaper mean?.** A guide to reading fault-tolerant resource claims, built around one routine that two papers improved by very different factors. Introduces Toffoli counts, logical qubits, and what a cost metric leaves out. Draws on: E2, E1.
4. **Can a laptop decoder beat matching?.** Error-correction decoding from first principles, what AlphaQubit 2 and its rivals really achieved, and what happened when we trained a small one with fair baselines. Draws on: E5, E6.
5. **If you can train it, can you simulate it?.** Quantum machine learning for people who know machine learning. Barren plateaus, dequantization, the claims that fell and the narrow ones still standing, with a replication readers can run. Draws on: E8, E9, E10.
6. **Fine-tuning a small decoder on real Google Willow data.** Classical and neural decoders on Google's public Willow hardware shots, and what it takes to give a neural decoder a fair attempt. Draws on: E6.
7. **Do quantum coding benchmarks measure anything?.** Saturated scores, a benchmark that never ran its tests, models that cannot be told apart statistically, and our own measurement of whether MCP servers and skills help. Draws on: E3, E4.
8. **Does IBM's local AI transpiler beat Qiskit?.** A gate-count, depth and compile-time comparison. The first version was withdrawn because the metric counted untranslated gates; rewritten 15 December from the corrected benchmark (gate count a tie, depth about 13% lower, about 14 times slower). Draws on: E12.
9. **Ten free minutes on a quantum computer.** What real hardware teaches that simulators do not, how to spend a tiny budget well, and what happened when an agent was given a target and a time limit. Draws on: E9, E11.

## Caveats on this map

- This map was assembled from web research on 3 and 4 December 2026. Roughly a third of the items were read from the primary paper. The rest were read from abstracts, vendor posts or trade press, and are marked as read secondhand where that matters most. Numbers are as the sources report them and none has been rerun here.
- Model names in late 2026 papers are reproduced as the sources print them.
- A few very recent arXiv identifiers should be rechecked before being cited in published writing.
- Not covered to a citable standard: Pasqal and QuEra machine learning results, quantum natural language processing, quantum Boltzmann machines on hardware, and queue times on the IBM free plan.
- When this map was written nothing had been test-installed. The workbench has since been installed and used for nine experiments; the root README and each experiment README hold the current state, and three reviews dated 15 December 2026 in docs/reviews/ correct several early results. The research sections here were not revised.
