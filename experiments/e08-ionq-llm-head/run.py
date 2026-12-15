"""E8: Replicating the IonQ quantum LLM fine-tuning head (arXiv:2504.08732) with fair controls.

Compares a 10-qubit Parameterized Quantum Circuit (PQC) classification head against:
  - L2-tuned Logistic Regression
  - C/kernel-tuned SVM (linear & RBF)
  - Matched-parameter MLP head
  - No-entanglement quantum ablation (single-qubit rotations only)
  - Shuffled-label quantum control (must land at ~50% chance)

All models are evaluated on identical sentence-transformer embeddings of SST-2 across
20 repeated seeds, with paired Wilcoxon / t-tests and exact McNemar tests.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats as sp_stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn

from qwb.ledger import Entry, Ledger
from qwb.referees import stats as qwb_stats

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / ".data" / "e08"


def load_sst2_embeddings(model_name: str = "sentence-transformers/paraphrase-mpnet-base-v2") -> dict[str, np.ndarray]:
    """Load or compute cached SST-2 train/validation sentence embeddings."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"sst2-{model_name.replace('/', '_')}.npz"
    if cache_file.exists():
        data = np.load(cache_file)
        return {k: data[k] for k in data.files}

    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer

    ds = load_dataset("nyu-mll/glue", "sst2")
    # Subsample 10,000 train examples deterministically so embedding takes ~15s on GPU
    rng = np.random.default_rng(42)
    tr_idx = rng.choice(len(ds["train"]), size=10_000, replace=False)
    tr_texts = [ds["train"][int(i)]["sentence"] for i in tr_idx]
    tr_labels = np.array([ds["train"][int(i)]["label"] for i in tr_idx], dtype=np.int64)
    val_texts = list(ds["validation"]["sentence"])
    val_labels = np.array(ds["validation"]["label"], dtype=np.int64)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = SentenceTransformer(model_name, device=device)
    x_tr = enc.encode(tr_texts, batch_size=256, show_progress_bar=False, normalize_embeddings=True)
    x_va = enc.encode(val_texts, batch_size=256, show_progress_bar=False, normalize_embeddings=True)

    out = {
        "x_train": x_tr.astype(np.float32),
        "y_train": tr_labels,
        "x_test": x_va.astype(np.float32),
        "y_test": val_labels,
    }
    np.savez_compressed(cache_file, **out)
    return out


class QuantumPQCHead(nn.Module):
    """Exact batched n-qubit statevector PQC classification head in PyTorch.

    Architecture:
      1. Linear projection from embedding dim -> n_qubits angles. encoding="bounded" (default since
         15 Dec 2026) maps to [0, pi] with pi/2 * (1 + tanh(z)), where <Z> = cos(angle) is monotone, so
         the sign of the projection survives. encoding="tanh_pi" is the original pi * tanh(z) in [-pi, pi]:
         cos is even, so z and -z encode alike and the head could only memorise (direction review 2.1).
      2. Angle encoding: RY(x_i) on each qubit.
      3. `layers` variational blocks: RY(theta) + RZ(phi) on every qubit, followed by
         a ring of CNOT gates (omitted when `entangle=False`).
      4. Measurement: expectation value <Z_0> + ... + <Z_{n-1}> mapped linearly to 1 logit.
    """

    def __init__(self, in_dim: int, n_qubits: int = 10, layers: int = 3, *, entangle: bool = True,
                 encoding: str = "bounded"):
        super().__init__()
        if encoding not in ("bounded", "tanh_pi"):
            raise ValueError(encoding)
        self.encoding = encoding
        self.n_qubits = n_qubits
        self.layers = layers
        self.entangle = entangle
        self.proj = nn.Linear(in_dim, n_qubits)
        self.theta_y = nn.Parameter(torch.randn(layers, n_qubits) * 0.2)
        self.theta_z = nn.Parameter(torch.randn(layers, n_qubits) * 0.2)
        self.readout = nn.Linear(n_qubits, 1)

        # Precompute Z-eigenvalues (+1/-1) for each qubit across the 2^n basis states
        basis = torch.arange(1 << n_qubits, dtype=torch.long)
        z_signs = torch.stack([1.0 - 2.0 * ((basis >> q) & 1).float() for q in range(n_qubits)], dim=0)
        self.register_buffer("z_signs", z_signs)  # (n_qubits, 2^n)

        # Precompute CNOT ring permutation indices
        cnot_perms = []
        for q in range(n_qubits):
            tgt = (q + 1) % n_qubits
            ctrl_mask = (basis >> q) & 1
            perm = basis ^ (ctrl_mask << tgt)
            cnot_perms.append(perm)
        self.register_buffer("cnot_perms", torch.stack(cnot_perms, dim=0))  # (n_qubits, 2^n)

    def _apply_ry(self, state: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
        # state: (B, 2^n) complex64; angles: (B, n_qubits) float32
        bsz = state.shape[0]
        n = self.n_qubits
        for q in range(n):
            c = torch.cos(angles[:, q] / 2.0).to(state.dtype).view(bsz, 1, 1)
            s = torch.sin(angles[:, q] / 2.0).to(state.dtype).view(bsz, 1, 1)
            # Reshape so qubit q is the middle axis of size 2 (LSB = qubit 0)
            st = state.view(bsz, 1 << (n - 1 - q), 2, 1 << q)
            s0 = st[:, :, 0, :]
            s1 = st[:, :, 1, :]
            new0 = c * s0 - s * s1
            new1 = s * s0 + c * s1
            state = torch.stack([new0, new1], dim=2).reshape(bsz, 1 << n)
        return state

    def _apply_rz(self, state: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
        # Diagonal phase: exp(-i * angle/2 * Z_q) across all qubits simultaneously
        # angles: (B, n_qubits), z_signs: (n_qubits, 2^n)
        phase = -0.5 * (angles @ self.z_signs)  # (B, 2^n)
        return state * torch.complex(torch.cos(phase), torch.sin(phase))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz = x.shape[0]
        z = self.proj(x)
        angles = torch.tanh(z) * np.pi if self.encoding == "tanh_pi" else (np.pi / 2) * (1.0 + torch.tanh(z))
        state = torch.zeros(bsz, 1 << self.n_qubits, dtype=torch.complex64, device=x.device)
        state[:, 0] = 1.0 + 0.0j
        state = self._apply_ry(state, angles)

        for layer in range(self.layers):
            ty = self.theta_y[layer].unsqueeze(0).expand(bsz, -1)
            tz = self.theta_z[layer].unsqueeze(0).expand(bsz, -1)
            state = self._apply_ry(state, ty)
            state = self._apply_rz(state, tz)
            if self.entangle:
                for q in range(self.n_qubits):
                    state = state[:, self.cnot_perms[q]]

        probs = state.real.square() + state.imag.square()  # (B, 2^n)
        exp_z = probs @ self.z_signs.T  # (B, n_qubits)
        return self.readout(exp_z).squeeze(-1)


class IonQStyleHead(nn.Module):
    """The head as arXiv:2504.08732 (section 3, figure 3) describes it, simulated exactly and without shot noise.

    1. Simulated quantum encoder (sQE): the raw embedding, zero-padded to 2^n and L2-normalised, is
       amplitude-encoded on n qubits; a trainable PQC (RY on every qubit, then a CNOT ring, per layer) runs,
       and the n Pauli-Z expectations form a latent vector in [-1, 1]^n. No classical projection.
    2. QPU circuit with data re-uploading: `reuploads` blocks, each angle-encoding the latent vector with
       RY(pi/2 * (1 + latent)), then CNOTs q -> q + c with the connectivity c growing per block
       (1, 2, ...), then trainable RY on every qubit.
    3. Readout: <Z> of qubit 0 only, mapped to a logit by a scale and bias (the paper's ablation without the
       linear layer, which it reports as slightly better).
    entangle=False drops every CNOT in both circuits. The paper's exact scale factor and per-block layout are not
    fully specified, so this is our reading of it.
    """

    def __init__(self, in_dim: int, n_qubits: int = 10, sqe_layers: int = 2, reuploads: int = 3, *, entangle: bool = True):
        super().__init__()
        if in_dim > (1 << n_qubits):
            raise ValueError(f"{in_dim} values do not fit in {n_qubits} qubits")
        self.n, self.in_dim, self.entangle = n_qubits, in_dim, entangle
        self.sqe_layers, self.reuploads = sqe_layers, reuploads
        self.sqe_theta = nn.Parameter(torch.randn(sqe_layers, n_qubits) * 0.2)
        self.qpu_theta = nn.Parameter(torch.randn(reuploads, n_qubits) * 0.2)
        self.scale = nn.Parameter(torch.tensor(3.0))
        self.bias = nn.Parameter(torch.tensor(0.0))
        basis = torch.arange(1 << n_qubits, dtype=torch.long)
        self.register_buffer("z_signs", torch.stack([1.0 - 2.0 * ((basis >> q) & 1).float() for q in range(n_qubits)]))
        perms = {}
        for c in range(1, n_qubits):
            perms[c] = torch.stack([basis ^ (((basis >> q) & 1) << ((q + c) % n_qubits)) for q in range(n_qubits)])
        self.register_buffer("cnot_perms", torch.stack([perms[c] for c in range(1, n_qubits)]))  # (n-1, n, 2^n)

    def _ry(self, state: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:  # real amplitudes stay real under RY and CNOT
        bsz, n = state.shape[0], self.n
        for q in range(n):
            c = torch.cos(angles[:, q] / 2).view(bsz, 1, 1)
            s_ = torch.sin(angles[:, q] / 2).view(bsz, 1, 1)
            st = state.view(bsz, 1 << (n - 1 - q), 2, 1 << q)
            state = torch.stack([c * st[:, :, 0] - s_ * st[:, :, 1], s_ * st[:, :, 0] + c * st[:, :, 1]], dim=2).reshape(bsz, 1 << n)
        return state

    def _cnots(self, state: torch.Tensor, c: int) -> torch.Tensor:
        if self.entangle:
            for q in range(self.n):
                state = state[:, self.cnot_perms[(c - 1) % (self.n - 1), q]]
        return state

    def latent(self, x: torch.Tensor) -> torch.Tensor:
        bsz = x.shape[0]
        state = torch.zeros(bsz, 1 << self.n, device=x.device, dtype=x.dtype)
        state[:, : self.in_dim] = x
        state = state / state.norm(dim=1, keepdim=True).clamp_min(1e-12)
        for layer in range(self.sqe_layers):
            state = self._cnots(self._ry(state, self.sqe_theta[layer].expand(bsz, -1)), 1)
        return state.square() @ self.z_signs.T  # (B, n) in [-1, 1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz = x.shape[0]
        lat = self.latent(x)
        enc = (np.pi / 2) * (1.0 + lat)
        state = torch.zeros(bsz, 1 << self.n, device=x.device, dtype=x.dtype)
        state[:, 0] = 1.0
        for b in range(self.reuploads):
            state = self._ry(state, enc)
            state = self._cnots(state, 1 + b)
            state = self._ry(state, self.qpu_theta[b].expand(bsz, -1))
        z0 = state.square() @ self.z_signs[0]
        return self.scale * z0 + self.bias


class MatchedMLPHead(nn.Module):
    """Classical small neural head matched to the PQC's bottleneck width."""

    def __init__(self, in_dim: int, hidden: int = 10, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_torch_head(
    model_fn,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    *,
    device: str,
    seed: int,
    lrs: tuple[float, ...] = (3e-3, 1e-2),
    wds: tuple[float, ...] = (1e-4, 1e-2),
    epochs: int = 200,
    batch: int = 16,
    eval_every: int = 10,
) -> tuple[np.ndarray, dict]:
    """Mini-batch AdamW over a small lr x weight-decay grid. Every eval_every epochs the validation accuracy is
    checked and the best (config, epoch) is kept, so every head gets the same early stopping. Returns test
    predictions of the best checkpoint and its diagnostics (train accuracy and loss, validation accuracy)."""
    best = {"val_acc": -1.0}
    best_preds = None
    xt = torch.from_numpy(x_tr).to(device)
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    xv = torch.from_numpy(x_va).to(device)
    xe = torch.from_numpy(x_te).to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    n = len(xt)

    for lr in lrs:
        for wd in wds:
            torch.manual_seed(seed)
            model = model_fn().to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
            gen = torch.Generator().manual_seed(seed)
            for epoch in range(1, epochs + 1):
                model.train()
                perm = torch.randperm(n, generator=gen).to(device)
                for i in range(0, n, batch):
                    j = perm[i:i + batch]
                    opt.zero_grad(set_to_none=True)
                    loss_fn(model(xt[j]), yt[j]).backward()
                    opt.step()
                if epoch % eval_every and epoch != epochs:
                    continue
                model.eval()
                with torch.no_grad():
                    va_acc = float(((model(xv) > 0).cpu().numpy() == y_va).mean())
                    if va_acc > best["val_acc"]:
                        out_tr = model(xt)
                        best = {"val_acc": va_acc, "lr": lr, "wd": wd, "epoch": epoch,
                                "train_acc": float(((out_tr > 0).float() == yt).float().mean()),
                                "train_loss": float(loss_fn(out_tr, yt))}
                        best_preds = (model(xe) > 0).cpu().numpy().astype(np.int64)
    return best_preds, best


MODEL_NAMES = [
    "logistic_regression",
    "svm_tuned",
    "mlp_matched",
    "quantum_pqc",                # angle-encoded head, CNOT ring, bounded input map
    "quantum_pqc_no_entangle",
    "quantum_pqc_shuffled_control",
    "ionq_style",                 # amplitude-encoded sQE + re-uploading circuit, as arXiv:2504.08732 describes
    "ionq_style_no_entangle",
    "ionq_style_shuffled_control",
]
REFERENCE = "ionq_style"


def head_factories(in_dim: int, n_qubits: int, sqe_layers: int) -> dict:
    return {
        "mlp_matched": lambda: MatchedMLPHead(in_dim, hidden=n_qubits),
        "quantum_pqc": lambda: QuantumPQCHead(in_dim, n_qubits=n_qubits, layers=3, entangle=True),
        "quantum_pqc_no_entangle": lambda: QuantumPQCHead(in_dim, n_qubits=n_qubits, layers=3, entangle=False),
        "ionq_style": lambda: IonQStyleHead(in_dim, n_qubits=n_qubits, sqe_layers=sqe_layers, reuploads=3, entangle=True),
        "ionq_style_no_entangle": lambda: IonQStyleHead(in_dim, n_qubits=n_qubits, sqe_layers=sqe_layers, reuploads=3,
                                                        entangle=False),
    }


def run_seed(job: dict) -> dict:
    """One seed of one regime: every head on the same split. Runs in a worker process."""
    torch.set_num_threads(job.get("threads", 1))
    data, seed, n_train, n_val = job["data"], job["seed"], job["n_train"], job["n_val"]
    n_qubits, device, epochs, batch = job["n_qubits"], job["device"], job["epochs"], job["batch"]
    x_pool, y_pool = data["x_train"], data["y_train"]
    x_te_raw, y_te = data["x_test"], data["y_test"]
    in_dim = x_pool.shape[1]
    rng = np.random.default_rng(1000 + seed)
    idx0 = rng.choice(np.where(y_pool == 0)[0], size=(n_train + n_val) // 2, replace=False)
    idx1 = rng.choice(np.where(y_pool == 1)[0], size=(n_train + n_val) - (n_train + n_val) // 2, replace=False)
    tr_idx = np.concatenate([idx0[: n_train // 2], idx1[: n_train - n_train // 2]])
    va_idx = np.concatenate([idx0[n_train // 2 :], idx1[n_train - n_train // 2 :]])
    rng.shuffle(tr_idx)
    rng.shuffle(va_idx)
    scaler = StandardScaler()
    x_tr = scaler.fit_transform(x_pool[tr_idx]).astype(np.float32)
    x_va = scaler.transform(x_pool[va_idx]).astype(np.float32)
    x_te = scaler.transform(x_te_raw).astype(np.float32)
    # the IonQ-style head amplitude-encodes the raw (unit-norm) embedding, as the paper does
    raw = (x_pool[tr_idx].astype(np.float32), x_pool[va_idx].astype(np.float32), x_te_raw.astype(np.float32))
    y_tr, y_va = y_pool[tr_idx], y_pool[va_idx]
    slice77 = rng.choice(len(y_te), size=77, replace=False)
    y_tr_shuf = rng.permutation(y_tr)

    preds, diag = {}, {}
    best_acc, best_p = -1.0, None
    for c in (0.01, 0.1, 1.0, 10.0, 100.0):
        clf = LogisticRegression(C=c, max_iter=1000, random_state=seed).fit(x_tr, y_tr)
        va_a = float((clf.predict(x_va) == y_va).mean())
        if va_a > best_acc:
            best_acc, best_p = va_a, clf.predict(x_te)
            diag["logistic_regression"] = {"val_acc": va_a, "C": c, "train_acc": float((clf.predict(x_tr) == y_tr).mean())}
    preds["logistic_regression"] = best_p
    best_acc, best_p = -1.0, None
    for kernel in ("linear", "rbf"):
        for c in (0.1, 1.0, 10.0):
            clf = SVC(C=c, kernel=kernel, random_state=seed).fit(x_tr, y_tr)
            va_a = float((clf.predict(x_va) == y_va).mean())
            if va_a > best_acc:
                best_acc, best_p = va_a, clf.predict(x_te)
                diag["svm_tuned"] = {"val_acc": va_a, "C": c, "kernel": kernel, "train_acc": float((clf.predict(x_tr) == y_tr).mean())}
    preds["svm_tuned"] = best_p

    fac = head_factories(in_dim, n_qubits, job["sqe_layers"])
    kw = dict(device=device, seed=seed, epochs=epochs, batch=batch, lrs=job["lrs"], wds=job["wds"])
    names = job["heads"]
    for name in ("mlp_matched", "quantum_pqc", "quantum_pqc_no_entangle"):
        if name in names:
            preds[name], diag[name] = train_torch_head(fac[name], x_tr, y_tr, x_va, y_va, x_te, **kw)
    if "quantum_pqc_shuffled_control" in names:
        preds["quantum_pqc_shuffled_control"], diag["quantum_pqc_shuffled_control"] = train_torch_head(
            fac["quantum_pqc"], x_tr, y_tr_shuf, x_va, y_va, x_te, **kw)
    for name in ("ionq_style", "ionq_style_no_entangle"):
        if name in names:
            preds[name], diag[name] = train_torch_head(fac[name], raw[0], y_tr, raw[1], y_va, raw[2], **kw)
    if "ionq_style_shuffled_control" in names:
        preds["ionq_style_shuffled_control"], diag["ionq_style_shuffled_control"] = train_torch_head(
            fac["ionq_style"], raw[0], y_tr_shuf, raw[1], y_va, raw[2], **kw)

    out = {"seed": seed, "acc": {}, "acc_n77": {}, "diag": diag, "wrong": {}}
    for m in [m for m in MODEL_NAMES if m in preds]:
        w = preds[m] != y_te
        out["acc"][m] = float(1.0 - w.mean())
        out["acc_n77"][m] = float(1.0 - w[slice77].mean())
        out["wrong"][m] = w
    print(f"[n_tr={n_train}] seed {seed}: " + " ".join(f"{m}={v:.3f}" for m, v in out["acc"].items()), flush=True)
    return out


def summarise(per_seed: list[dict], n_train: int) -> dict:
    """Across-seed summary. Each seed is one paired observation (the test set is shared, so pooling McNemar across
    seeds would count the same 872 sentences 20 times; code review M5). Intervals use the t quantile."""
    n = len(per_seed)
    tq = float(sp_stats.t.ppf(0.975, n - 1)) if n > 1 else float("nan")
    present = [m for m in MODEL_NAMES if m in per_seed[0]["acc"]]
    ref = np.array([r["acc"][REFERENCE] for r in per_seed])
    summary = {}
    for m in present:
        arr = np.array([r["acc"][m] for r in per_seed])
        arr77 = np.array([r["acc_n77"][m] for r in per_seed])
        sd = float(arr.std(ddof=1)) if n > 1 else 0.0
        entry = {
            "mean_acc": round(float(arr.mean()), 5), "std_acc": round(sd, 5),
            "ci95_half_t": round(tq * sd / np.sqrt(n), 5) if n > 1 else None,
            "mean_acc_n77": round(float(arr77.mean()), 5),
            "std_acc_n77": round(float(arr77.std(ddof=1)), 5) if n > 1 else None,
            "mean_train_acc": round(float(np.mean([r["diag"][m]["train_acc"] for r in per_seed])), 5),
            "seeds": [round(float(x), 5) for x in arr],
        }
        if m != REFERENCE and n > 1:
            diff = ref - arr
            entry["ionq_style_minus_model"] = round(float(diff.mean()), 5)
            entry["paired_t_p"] = float(sp_stats.ttest_rel(ref, arr).pvalue)
            try:
                entry["wilcoxon_p"] = float(sp_stats.wilcoxon(diff).pvalue)
            except ValueError:
                entry["wilcoxon_p"] = 1.0
            s0 = per_seed[0]  # one McNemar on a single seed, where the shots are independent
            entry["mcnemar_seed0"] = qwb_stats.mcnemar(s0["wrong"][REFERENCE], s0["wrong"][m])
        summary[m] = entry
        print(f"[n_tr={n_train:3d}] {m:30s} test={entry['mean_acc']*100:.2f}% ± {(entry['ci95_half_t'] or 0)*100:.2f}% "
              f"train={entry['mean_train_acc']*100:.1f}%", flush=True)
    summary["_diagnostics_per_seed"] = [{"seed": r["seed"], **{m: r["diag"][m] for m in present}} for r in per_seed]
    return summary


def run_regime(data, *, n_train: int, n_val: int, seeds: list[int], workers: int, **job) -> dict:
    jobs = [{"data": data, "seed": s, "n_train": n_train, "n_val": n_val, **job} for s in seeds]
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as pool:
            per_seed = pool.map(run_seed, jobs)
    else:
        per_seed = [run_seed(j) for j in jobs]
    return summarise(sorted(per_seed, key=lambda r: r["seed"]), n_train)


def synthetic(seed: int, n: int, centred: bool) -> tuple[np.ndarray, np.ndarray]:
    """Linearly separable 768-dimension two-class data. centred=False adds a shared mean and normalises each
    vector, like sentence embeddings, which amplitude encoding needs (it cannot tell x from -x)."""
    rng, r7 = np.random.default_rng(seed), np.random.default_rng(7)
    w, mu = r7.normal(size=768), r7.normal(size=768)
    y = rng.integers(0, 2, size=n)
    if centred:
        x = rng.normal(size=(n, 768)) + np.outer(2 * y - 1, w / np.linalg.norm(w)) * 2.5
    else:
        x = mu * 0.6 + rng.normal(size=(n, 768)) * 0.5 + np.outer(2 * y - 1, w / np.linalg.norm(w))
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
    return x.astype(np.float32), y


def self_test(device: str) -> dict:
    """Positive control (direction review 2.1): on an easy separable problem the no-entanglement angle head must
    come within 3 points of logistic regression. Also reports the original tanh_pi map, which fails."""
    xtr, ytr = synthetic(0, 128, True)
    xva, yva = synthetic(50, 64, True)
    xte, yte = synthetic(100, 872, True)
    sc = StandardScaler().fit(xtr)
    xtr, xva, xte = (sc.transform(v).astype(np.float32) for v in (xtr, xva, xte))
    lr = max(float((LogisticRegression(C=c, max_iter=2000).fit(xtr, ytr).predict(xte) == yte).mean()) for c in (0.01, 0.1, 1.0))
    res = {"logistic_regression": lr}
    kw = dict(device=device, seed=0, epochs=150, batch=128, lrs=(1e-2,), wds=(1e-4,))
    for name, fn in [("mlp_matched", lambda: MatchedMLPHead(768, 10)),
                     ("pqc_no_entangle_bounded", lambda: QuantumPQCHead(768, 10, 3, entangle=False)),
                     ("pqc_no_entangle_tanh_pi", lambda: QuantumPQCHead(768, 10, 3, entangle=False, encoding="tanh_pi")),
                     ("pqc_entangled_bounded", lambda: QuantumPQCHead(768, 10, 3, entangle=True))]:
        p, d = train_torch_head(fn, xtr, ytr, xva, yva, xte, **kw)
        res[name] = {"test_acc": float((p == yte).mean()), **d}
        print(f"self-test {name:26s} test={res[name]['test_acc']:.3f} train={d['train_acc']:.3f}", flush=True)
    print(f"self-test logistic_regression          test={lr:.3f}", flush=True)
    res["passed"] = res["pqc_no_entangle_bounded"]["test_acc"] >= lr - 0.03
    print("self-test", "PASSED" if res["passed"] else "FAILED", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-qubits", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--device", default="cpu", help="the heads are tiny; CPU worker processes are faster than one GPU")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--sqe-layers", type=int, default=8)
    ap.add_argument("--self-test", action="store_true", help="run only the synthetic positive control")
    ap.add_argument("--label", default="v2")
    ap.add_argument("--heads", nargs="+", default=MODEL_NAMES[2:], help="torch heads to train (LR and SVM always run)")
    ap.add_argument("--regimes", nargs="+", type=int, default=[64, 512], choices=[64, 512])
    args = ap.parse_args()

    t0 = time.perf_counter()
    st = self_test(args.device)
    if args.self_test:
        raise SystemExit(0 if st["passed"] else 1)
    if not st["passed"]:
        raise SystemExit("positive control failed: not running the comparison")
    data = load_sst2_embeddings()
    seeds = list(range(args.seeds))
    if REFERENCE not in args.heads:
        raise SystemExit(f"--heads must include {REFERENCE}")
    job = dict(n_qubits=args.n_qubits, device=args.device, sqe_layers=args.sqe_layers, epochs=args.epochs,
               lrs=(3e-3, 1e-2), wds=(1e-4,), workers=args.workers, heads=args.heads)
    few_shot = run_regime(data, n_train=64, n_val=32, seeds=seeds, batch=16, **job) if 64 in args.regimes else None
    higher_data = run_regime(data, n_train=512, n_val=128, seeds=seeds, batch=32, **job) if 512 in args.regimes else None

    wall = round(time.perf_counter() - t0, 1)
    out = ROOT / "results" / "e08" / f"sst2-{args.seeds}seeds-{args.n_qubits}q-{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": {
            "dataset": "glue/sst2",
            "backbone": "sentence-transformers/paraphrase-mpnet-base-v2",
            **{k: v for k, v in vars(args).items() if k != "self_test"},
            "batch": {"64": 16, "512": 32}, "lrs": job["lrs"], "wds": job["wds"],
            "selection": "best validation accuracy over lr grid and every 10th epoch, same for every head",
            "test_size": len(data["y_test"]),
            "torch": torch.__version__,
        },
        "self_test": st,
        "few_shot_64": few_shot,
        "higher_data_512": higher_data,
        "wall_seconds": wall,
    }
    out.write_text(json.dumps(payload, indent=1))
    Ledger().add(Entry(experiment="e08", run=out.stem, model=f"pqc-and-ionq-style-{args.n_qubits}q-vs-classical",
                       wall_seconds=wall, note=f"sst2 {args.seeds} seeds few_shot+512 device={args.device} workers={args.workers}"))
    print(f"wrote {out.relative_to(ROOT)} in {wall:.1f}s", flush=True)


if __name__ == "__main__":
    main()
