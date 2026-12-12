# Contributing

Contributions, replications, bug reports, and stronger classical baselines are welcome.

## Setup

Requires [uv](https://docs.astral.sh/uv/) (Python 3.12 is fetched automatically):

```bash
uv sync --extra notebooks --extra dev
uv run pytest tests
uv run ruff check qwb tests
```

## House Rules

Every experiment added to `experiments/` must follow the project's five rules:

1. **Independent referee:** Every claim is checked by code that does not depend on the model being tested.
2. **Fair baselines and controls:** Every quantum or neural result ships with a tuned classical baseline, repeated seeds, and a control that should fail (e.g., shuffled labels).
3. **Cost ledger:** Every run records its cost (tokens, dollars, Colab units, QPU seconds, wall time) in `results/ledger.jsonl`.
4. **Hardware guard:** Nothing touches real quantum hardware except through `qwb.qpu.BudgetGuard`, which stays off unless `QWB_ALLOW_QPU=1` is set.
5. **No self-grading:** Tests written by a model are never the only check on code written by a model.

## Pull Requests

- Keep changes scoped and include tests for referee or library changes.
- Run `uv run pytest tests` and `uv run ruff check` before opening a PR.
- Never commit secrets, `.env` files, or large binary datasets/checkpoints (`.data/`, `.ckpt/`).
