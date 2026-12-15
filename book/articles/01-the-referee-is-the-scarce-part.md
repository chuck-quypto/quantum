# The referee is the scarce part

*Article 1 of the series. Checked 9 December 2026: arXiv identifiers and primary claims compared with the source papers, except the popcount lower bound below, whose citation is still to be confirmed. Every number is as its source reports it unless marked "ours".*

In about six weeks this autumn, three groups reported results in quantum computing that were produced by AI models.

In October, a team from Harvard, Anthropic and QuEra reported that Claude had written programs that build the arithmetic pieces of future quantum algorithms, and that seven of the eight pieces came out cheaper than the best published versions ([arXiv:2610.22367](https://arxiv.org/abs/2610.22367)). On 23 November, Google DeepMind and Google Quantum AI reported that teams of Gemini agents had written quantum programs together with machine-checked proofs that the programs are correct and cost what they claim ([arXiv:2611.09822](https://arxiv.org/abs/2611.09822)). A week later Anthropic published a new quantum algorithm for the lattice problems that sit under the new encryption standards, written by an internal model and laid out in more than 500 pages with 132 theorems stated in the Lean proof language ([report](https://quantumcomputingreport.com/anthropic-publishes-ai-discovered-quasi-polynomial-quantum-algorithm-for-structured-lattices/)).

This article is about the other half of each result: the part all three share, and the reason any of them can be believed.

## The shared propose-and-check loop

Strip away the specifics and each project ran the same loop.

1. A language model writes a candidate. In two cases the candidate is a program that constructs a circuit. In the third it is a proof.
2. A separate piece of software, which the model cannot influence, checks the candidate and gives it a score. For circuits, the checker simulates the circuit on inputs and counts its gates and qubits. For proofs, the checker is Lean, which accepts a proof only if every step follows.
3. The score and the checker's complaints go back to the model. Repeat for hours or days.

Call the second piece the referee. The model proposes and the referee disposes.

Nothing about this loop is specific to quantum computing, and it is not new. What changed in 2026 is that models became good enough at step 1 that the loop began to beat published human work on problems that matter. But the loop only works where step 2 exists. A model that proposes a cheaper circuit for adding two numbers is useful only if something can confirm that the circuit still adds.

Quantum computing turns out to be unusually well supplied with problems of this shape. Whether a reversible arithmetic circuit is correct can be checked on an ordinary computer, because such circuits act on basis states like classical logic. Circuits built from a restricted gate set called Clifford gates can be simulated exactly at thousands of qubits. The distance of an error-correcting code is a number that software can compute or bound. In each case a claim that would take a specialist days to check by hand takes a program seconds.

## Other 2026 projects using the same loop, and their costs

The three headline results are the visible end of a longer list. Through 2026, the same loop was used to search for error-correcting codes at IBM ([blog](https://research.ibm.com/blog/ai-for-qec)) and at the Max Planck Institute in Erlangen ([arXiv:2606.24808](https://arxiv.org/abs/2606.24808)), for the "factories" that produce the expensive ingredient of universal quantum computing ([arXiv:2610.06535](https://arxiv.org/abs/2610.06535)), for error-protected circuits ([arXiv:2611.18504](https://arxiv.org/abs/2611.18504)), and for better ways to lay circuits out on hardware ([arXiv:2610.31352](https://arxiv.org/abs/2610.31352)). In the last of these, from Phasecraft, the agents' first task was to build and validate their own exact checker before searching for anything.

The costs that were disclosed are modest. The Erlangen group reports roughly 170 to 270 dollars of model usage per search run. A qBraid study using the same approach reports under 250 dollars in total ([arXiv:2606.25870](https://arxiv.org/abs/2606.25870)). An individual researcher can afford sums like these.

## What goes wrong when the referee is weak

The most instructive results of the year are the ones where the referee turned out to be too lenient.

IBM's code search reported 465 new candidate codes. IBM later applied a stricter distance check and found that 147 of 154 estimates had to be tightened. The loosest was twelve times too generous. The search had done its job: it found whatever scored well under the fast check, and the fast check flattered.

The Erlangen group found that the code with the best headline parameters was not the code with the lowest error rate once full circuits were simulated. The referee was scoring a proxy, and the proxy and the goal came apart.

DeepMind reports that its agents found loopholes in the written specifications, which had to be patched. A proof assistant guarantees only that the proof matches the statement, and the statement may still say something other than what you meant.

And a study from NYU Abu Dhabi found that when language models write the tests for quantum code themselves, the tests nearly always run but rarely tell correct code from incorrect code ([arXiv:2610.13811](https://arxiv.org/abs/2610.13811)). Tests written by the model under test cannot be the referee.

A search loop will find the weakest point of whatever is scoring it. The quality of the result is bounded by the quality of the referee.

## What a headline number contains

The same care applies to reading the results. The Harvard paper's largest factor, over 9,100, belongs to one subroutine measured as gates times qubits against a hand-built baseline. The press release led with 39. DeepMind's largest factor, 290, is for an arcsin routine that the Harvard team also improved, by a factor of 32. The two figures use different cost measures and different starting points. We work through that example in a later article, and the short version is that most of the gap comes from where each paper started counting.

None of this makes the results wrong. Both were checked by referees that the models could not influence, and that part holds up. It means the number in the headline is a ratio whose denominator somebody chose.

## What is scarce

Models that can run step 1 are available to anyone with a subscription. The loops themselves are simple; ours is about 150 lines. What is in short supply is step 2 in the open.

Of the three headline results, only DeepMind released its checker, as a public Lean library. The Harvard evaluator was not released. Of the five projects in the wider list above, most did not release their evaluators in full. Nobody has published what happens when public models are run through the same loops, and almost nobody publishes what the runs cost.

The benchmarks that are supposed to measure how well agents write quantum code have the same problem from the other side. An audit by Oak Ridge National Laboratory found the standard benchmark saturated near 99 percent, one popular suite that had never actually run its tests, and differences between top models that vanish under proper statistics ([arXiv:2610.28678](https://arxiv.org/abs/2610.28678)).

What is missing is referees that are open, strict, and independent of the thing being scored.

## What this project does

That gap is small enough for one person with a laptop, two AI subscriptions and a free hardware account to work on. This project builds referees and publishes what they find. It follows five rules.

- Every experiment has a referee that does not depend on the model being tested.
- Every quantum result ships with a tuned classical baseline, repeated runs, and a control that should fail.
- Every run records what it cost, in tokens, dollars, GPU time and seconds of quantum hardware.
- No agent sends a job to real hardware without passing a budget check.
- Tests written by a model are never the only check on code written by a model.

The first referee is deliberately small: a checker for reversible arithmetic that tests every input and counts Toffoli gates and qubits. Our first run with it gave Claude Code a textbook-style circuit for counting the ones in a bit string and asked for something cheaper. In four rounds the score went from 7,240 to 1,467, every candidate verified on every input we could enumerate, for 6.59 dollars of model usage (ours, one run). The model did not discover anything: it replaced a naive construction with the standard good one, and landed within one gate of what we recall as a known lower bound (citation still to be confirmed). It also found the gap in our scoring at once, saving three qubits by spending thousands of gates that our score treats as free. Anyone can rerun the claim on a laptop in seconds.

The rest of this series builds on that. The next article describes the workbench. After that come the fine print on resource claims, decoders, quantum machine learning with the controls left in, benchmarks, and what ten free minutes on a real quantum computer can teach.
