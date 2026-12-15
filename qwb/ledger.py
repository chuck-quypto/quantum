"""Append-only cost ledger.

Every run of every experiment records what it cost: tokens, dollars, Colab compute
units, QPU seconds and wall-clock time. Published results quote these numbers.

The ledger is a JSON-lines file so that concurrent runs can append safely and so
that it diffs well in git.
"""
from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
# Anchored to the repository, not the working directory: the QPU budget guard reads past
# spend from this file, so running from another directory must not make it look empty.
REPO_LEDGER = REPO_ROOT / "results" / "ledger.jsonl"


def default_path() -> Path:
    """The ledger path: $QWB_LEDGER if set (made absolute), otherwise the repository's ledger."""
    env = os.environ.get("QWB_LEDGER")
    return Path(env).expanduser().resolve() if env else REPO_LEDGER


DEFAULT_PATH = REPO_LEDGER  # kept for backward compatibility; use default_path()


@dataclass
class Entry:
    experiment: str
    run: str
    model: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    usd: float = 0.0
    colab_units: float = 0.0
    qpu_seconds: float = 0.0
    wall_seconds: float = 0.0
    note: str = ""
    ts: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))


class Ledger:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path is not None else default_path()

    def add(self, entry: Entry) -> Entry:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(asdict(entry), sort_keys=True) + "\n")
        return entry

    def entries(self) -> list[Entry]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text().splitlines():
            if line.strip():
                out.append(Entry(**json.loads(line)))
        return out

    def total(self, field_name: str, *, experiment: str | None = None, since: datetime | None = None) -> float:
        total = 0.0
        for e in self.entries():
            if experiment and e.experiment != experiment:
                continue
            if since and datetime.fromisoformat(e.ts) < since:
                continue
            total += getattr(e, field_name)
        return total

    @contextmanager
    def timed(self, experiment: str, run: str, **kw) -> Iterator[Entry]:
        """Time a block and append one entry when it exits, even on error."""
        entry = Entry(experiment=experiment, run=run, **kw)
        start = time.perf_counter()
        try:
            yield entry
        finally:
            entry.wall_seconds = round(time.perf_counter() - start, 3)
            self.add(entry)

    def summary(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for e in self.entries():
            row = out.setdefault(e.experiment, dict(runs=0, tokens_in=0, tokens_out=0, usd=0.0,
                                                    colab_units=0.0, qpu_seconds=0.0, wall_seconds=0.0))
            row["runs"] += 1
            for k in ("tokens_in", "tokens_out", "usd", "colab_units", "qpu_seconds", "wall_seconds"):
                row[k] += getattr(e, k)
        return out


def main() -> None:
    led = Ledger()
    summary = led.summary()
    if not summary:
        print(f"no entries in {led.path}")
        return
    cols = ["runs", "tokens_in", "tokens_out", "usd", "colab_units", "qpu_seconds", "wall_seconds"]
    print(f"{'experiment':28}" + "".join(f"{c:>14}" for c in cols))
    for name, row in sorted(summary.items()):
        print(f"{name:28}" + "".join(f"{row[c]:>14.2f}" for c in cols))


if __name__ == "__main__":
    main()
