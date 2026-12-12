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
      1. Linear projection from embedding dim -> n_qubits angles (tanh-scaled to [-pi, pi]).
      2. Angle encoding: RY(x_i) on each qubit.
      3. `layers` variational blocks: RY(theta) + RZ(phi) on every qubit, followed by
         a ring of CNOT gates (omitted when `entangle=False`).
      4. Measurement: expectation value <Z_0> + ... + <Z_{n-1}> mapped linearly to 1 logit.
    """

    def __init__(self, in_dim: int, n_qubits: int = 10, layers: int = 3, *, entangle: bool = True):
        super().__init__()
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
        angles = torch.tanh(self.proj(x)) * np.pi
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
    epochs: int = 40,
) -> tuple[np.ndarray, float]:
    best_val = -1.0
    best_preds = None
    xt = torch.from_numpy(x_tr).to(device)
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    xv = torch.from_numpy(x_va).to(device)
    xe = torch.from_numpy(x_te).to(device)
    loss_fn = nn.BCEWithLogitsLoss()

    for lr in lrs:
        for wd in wds:
            torch.manual_seed(seed)
            model = model_fn().to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
            for _ in range(epochs):
                model.train()
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(xt), yt)
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                va_pred = (model(xv) > 0).cpu().numpy().astype(np.int64)
                va_acc = float((va_pred == y_va).mean())
                if va_acc > best_val:
                    best_val = va_acc
                    best_preds = (model(xe) > 0).cpu().numpy().astype(np.int64)
    return best_preds, best_val


def run_regime(
    data: dict[str, np.ndarray],
    *,
    n_train: int,
    n_val: int,
    seeds: list[int],
    n_qubits: int,
    device: str,
) -> dict:
    x_pool, y_pool = data["x_train"], data["y_train"]
    x_te_raw, y_te = data["x_test"], data["y_test"]
    in_dim = x_pool.shape[1]

    model_names = [
        "logistic_regression",
        "svm_tuned",
        "mlp_matched",
        f"quantum_pqc_{n_qubits}q",
        f"quantum_no_entangle_{n_qubits}q",
        f"quantum_shuffled_control_{n_qubits}q",
    ]
    accs: dict[str, list[float]] = {m: [] for m in model_names}
    accs_77: dict[str, list[float]] = {m: [] for m in model_names}
    pooled_wrong: dict[str, list[np.ndarray]] = {m: [] for m in model_names}

    for seed in seeds:
        rng = np.random.default_rng(1000 + seed)
        # Balanced stratified draw of n_train + n_val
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
        y_tr, y_va = y_pool[tr_idx], y_pool[va_idx]

        # 77-example validation slice (same size as IonQ's 77-example validation split)
        slice77 = rng.choice(len(y_te), size=77, replace=False)

        preds: dict[str, np.ndarray] = {}

        # 1. Logistic Regression (L2-tuned on val)
        best_acc, best_p = -1.0, None
        for c in (0.01, 0.1, 1.0, 10.0, 100.0):
            clf = LogisticRegression(C=c, max_iter=1000, random_state=seed)
            clf.fit(x_tr, y_tr)
            va_a = float((clf.predict(x_va) == y_va).mean())
            if va_a > best_acc:
                best_acc, best_p = va_a, clf.predict(x_te)
        preds["logistic_regression"] = best_p

        # 2. SVM (linear + RBF, C-tuned on val)
        best_acc, best_p = -1.0, None
        for kernel in ("linear", "rbf"):
            for c in (0.1, 1.0, 10.0):
                clf = SVC(C=c, kernel=kernel, random_state=seed)
                clf.fit(x_tr, y_tr)
                va_a = float((clf.predict(x_va) == y_va).mean())
                if va_a > best_acc:
                    best_acc, best_p = va_a, clf.predict(x_te)
        preds["svm_tuned"] = best_p

        # 3. Matched-parameter MLP
        preds["mlp_matched"], _ = train_torch_head(
            lambda: MatchedMLPHead(in_dim, hidden=n_qubits),
            x_tr, y_tr, x_va, y_va, x_te, device=device, seed=seed,
        )

        # 4. Quantum PQC (entangled)
        q_name = f"quantum_pqc_{n_qubits}q"
        preds[q_name], _ = train_torch_head(
            lambda: QuantumPQCHead(in_dim, n_qubits=n_qubits, layers=3, entangle=True),
            x_tr, y_tr, x_va, y_va, x_te, device=device, seed=seed,
        )

        # 5. Quantum PQC (no entanglement ablation)
        noent_name = f"quantum_no_entangle_{n_qubits}q"
        preds[noent_name], _ = train_torch_head(
            lambda: QuantumPQCHead(in_dim, n_qubits=n_qubits, layers=3, entangle=False),
            x_tr, y_tr, x_va, y_va, x_te, device=device, seed=seed,
        )

        # 6. Shuffled-label quantum control
        shuf_name = f"quantum_shuffled_control_{n_qubits}q"
        y_tr_shuf = rng.permutation(y_tr)
        preds[shuf_name], _ = train_torch_head(
            lambda: QuantumPQCHead(in_dim, n_qubits=n_qubits, layers=3, entangle=True),
            x_tr, y_tr_shuf, x_va, y_va, x_te, device=device, seed=seed,
        )

        for m in model_names:
            w = preds[m] != y_te
            accs[m].append(float(1.0 - w.mean()))
            accs_77[m].append(float(1.0 - w[slice77].mean()))
            pooled_wrong[m].append(w)

    summary = {}
    q_key = f"quantum_pqc_{n_qubits}q"
    q_arr = np.array(accs[q_key])
    q_pool = np.concatenate(pooled_wrong[q_key])

    for m in model_names:
        arr = np.array(accs[m])
        arr77 = np.array(accs_77[m])
        mean = float(arr.mean())
        sd = float(arr.std(ddof=1))
        ci95 = float(1.96 * sd / np.sqrt(len(arr)))
        entry = {
            "mean_acc": round(mean, 5),
            "std_acc": round(sd, 5),
            "ci95_half": round(ci95, 5),
            "mean_acc_n77": round(float(arr77.mean()), 5),
            "std_acc_n77": round(float(arr77.std(ddof=1)), 5),
            "seeds": [round(x, 5) for x in accs[m]],
        }
        if m != q_key:
            diff = q_arr - arr
            t_stat, t_p = sp_stats.ttest_rel(q_arr, arr)
            try:
                _, w_p = sp_stats.wilcoxon(diff)
            except ValueError:
                w_p = 1.0
            entry["quantum_minus_model"] = round(float(diff.mean()), 5)
            entry["paired_t_p"] = float(t_p)
            entry["wilcoxon_p"] = float(w_p)
            entry["pooled_mcnemar"] = qwb_stats.mcnemar(q_pool, np.concatenate(pooled_wrong[m]))
        summary[m] = entry
        print(
            f"[n_tr={n_train:3d}] {m:34s} acc={mean*100:.2f}% ± {ci95*100:.2f}% "
            f"(N=77 std={arr77.std(ddof=1)*100:.2f}%)",
            flush=True,
        )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-qubits", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t0 = time.perf_counter()
    data = load_sst2_embeddings()
    seeds = list(range(args.seeds))

    few_shot = run_regime(data, n_train=64, n_val=32, seeds=seeds, n_qubits=args.n_qubits, device=args.device)
    higher_data = run_regime(data, n_train=512, n_val=128, seeds=seeds, n_qubits=args.n_qubits, device=args.device)

    wall = round(time.perf_counter() - t0, 1)
    out = ROOT / "results" / "e08" / f"sst2-{args.seeds}seeds-{args.n_qubits}q.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": {
            "dataset": "glue/sst2",
            "backbone": "sentence-transformers/paraphrase-mpnet-base-v2",
            "n_qubits": args.n_qubits,
            "seeds": args.seeds,
            "test_size": len(data["y_test"]),
            "device": args.device,
        },
        "few_shot_64": few_shot,
        "higher_data_512": higher_data,
        "wall_seconds": wall,
    }
    out.write_text(json.dumps(payload, indent=1))
    Ledger().add(
        Entry(
            experiment="e08",
            run=out.stem,
            model=f"pqc-{args.n_qubits}q-vs-classical",
            wall_seconds=wall,
            note=f"sst2 20 seeds few_shot+512 device={args.device}",
        )
    )
    print(f"wrote {out.relative_to(ROOT)} in {wall:.1f}s", flush=True)


if __name__ == "__main__":
    main()
