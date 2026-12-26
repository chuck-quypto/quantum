# Gemini beat Claude, until we matched the effort setting

![Illustration of two identical machines on a balance scale, one with its control dial turned far up and the other with its dial only halfway.](images/13-effort-hero.jpg)

*Article 13 of the series. Experiment E1, the referee kit: a language model proposes reversible circuits, and a referee checks every one, on every input for small sizes and on 262,144 random inputs for the largest, and scores it by Toffoli gates × qubits (lower is better). Runs from 18 and 25 to 26 December 2026. The full tables are in the [E1 README](https://github.com/chuck-quypto/quantum/blob/main/experiments/e01-referee-kit/README.md), and every circuit is in `results/e01/`.*

On Christmas Day we added a second model to our circuit search. By the evening it looked like a clear win for the newcomer. Google's Gemini Neon, running on a consumer Google plan, had beaten our earlier Claude results on three of five tasks. On one of them it was 40% better.

Then we found that the two models had not been run at the same setting. Once we matched it, most of the lead went away. This article is about how that happened, and why it is easy to miss.

## The setup

E1 gives a model a task, such as "build a circuit that squares an n-bit number". It also gives the model a baseline circuit and the referee's score. The model writes a Python file that builds the circuit. The referee simulates it on every input at small sizes and on a large random sample at the largest sizes, rejects anything wrong, and scores the rest. Each round shows the model its best earlier answers and asks for a better one. No tools are allowed. The model answers in one go, and the referee is the only judge.

![Flow diagram: a task and baseline go to a language model, which sends circuit code to the referee. The referee scores correct circuits and rejects wrong ones, and the best earlier answers go back to the model for the next round.](images/13-referee-loop.svg)

*One search round. The best earlier answers go back to the model for the next one.*

On 18 December, Claude (through Claude Code) ran four rounds on each of five tasks, plus extra rounds on two of them. On 25 December, Gemini Neon ran the same tasks from the same baselines, through Google's Antigravity command-line tool, with every tool call blocked.

## The first result looked decisive

| Task | Baseline | Claude, 4 rounds | Gemini, 4 rounds |
|---|---:|---:|---:|
| Multiplier | 54,656 | 27,261 | 26,436 |
| Square | 43,864 | 13,200 | **11,602** |
| Lookup | 254,912 | 2,432 | **1,277** |
| Majority | 17,270 | 2,058 | 2,058 |
| QROM | 254,912 | 10,674 | **8,151** |

After the same four rounds, Gemini was ahead on four tasks and level on the fifth. Claude's extra rounds on the multiplier had already reached 25,345, so against its best results Gemini led on three. We gave it four more rounds on square and QROM, and square fell to 7,944. Gemini had found a neat trick: track A − 2^(j−1) instead of A, so that every step always adds or subtracts, and no addition needs to be switched on and off by an input bit. At 16 bits that took the circuit from Claude's 249 Toffoli gates to 148, on the same 48 qubits.

We re-ran the referee on every best circuit, on two machines. Every score held.

## The setting we had not matched

To be fair, we then gave Claude four more rounds on square. It made no progress at all. All four answers were byte-for-byte copies of its earlier best, after only a few hundred tokens of thinking. Its first rounds had used 14,000 to 57,000.

That was odd enough to make us read the saved sessions. They showed the problem. Gemini had run as `gemini-4-neon-high`, its high-effort setting. Our Claude runs had pinned nothing: they used Claude Code's defaults, which the sessions showed were Fable 5.2 at **medium** effort. We had specified Gemini's setting by name and left Claude's to whatever the tool chose.

## Matching it

We tried both ways of evening it up.

**Claude at high effort.** One round on square, under a $10 cap. Claude spent its whole 128,000-token output limit on thinking in the first step. It was still working when the round hit its 45-minute limit. No answer came back, and the round cost about $10. So that question is still open.

**Gemini at medium effort.** Four rounds each on square and QROM, from the original baselines. This took about an hour and cost nothing extra on the Google plan.

| Best after 4 rounds | Gemini, medium | Claude, medium | Gemini, high |
|---|---:|---:|---:|
| Square | 13,176 | 13,200 | **11,602** |
| QROM | 14,534 | **10,674** | 8,151 |

![Bar chart of best scores after four rounds, lower is better. Square: Gemini medium 13,176, Claude medium 13,200, Gemini high 11,602. QROM: Gemini medium 14,534, Claude medium 10,674, Gemini high 8,151.](images/13-effort-scores.svg)

At the same setting, the two models are level on square. Their scores track each other round by round, and the final circuits cost the same at 16 bits. On QROM, the fair lookup test because its table is random data, Claude is 27% better. On both tasks Claude used about half as many output tokens.

For Gemini, effort made a big difference: 12% better on square and 44% better on QROM at high effort, for a bit more than twice the tokens.

## What we can and cannot say

- **The headline was mostly a settings difference.** At matched medium effort, Gemini's leads on square and QROM disappear, and on QROM the result flips.
- **We still don't know which model is better at its best.** Claude's one high-effort round did not finish within our time limit. A longer limit, or a task that needs less thinking per round, would be needed to test it.
- **"Medium" and "high" are each company's own labels.** At medium, Gemini wrote nearly twice as many tokens as Claude. Matching labels is not the same as matching compute.
- **This is one run per setting, on two tasks.** It is a hint, not a ranking. The multiplier, lookup and majority comparisons still mix effort levels.

## The lesson for anyone comparing models

We blocked tools on both sides and used identical prompts, baselines, referee and time limits. But we left Claude's model and effort to the tool's defaults, and the effort default decided the result.

The defaults in agent tools change, and they are rarely printed in the output. A model comparison should record every setting the run actually used, read back from the run itself and not from what you meant to pass. It should also treat effort as an experimental variable, the same way it treats the model. Our search script now logs thinking tokens and flags copied answers, so a model that stops trying can't pass as one that tried and failed.
