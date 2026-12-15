"""Shared helpers for the NTU AlphaQubitV2 decoder: pinned upstream, strict loading, layout swaps, inference."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

# Upstream code and weights the E6 results refer to. The notebook clones this exact commit.
NTU_REPO = "https://github.com/GrahamYan/ntu-decoder.git"
NTU_COMMIT = "9048933179a5a515453e54f2ca3a6f12e3206897"
NTU_HF_REPO = "Dreamworldsmile/ntu-surface-code-decoder"

# Non-learnable, code-dependent tensors. They are rebuilt from the mapper, never loaded.
LAYOUT_BUFFERS = (
    "gather_z", "valid_z", "z_neighbors", "z_hint_neighbors",
    "gather_x", "valid_x", "x_neighbors", "x_hint_neighbors",
    "spatial_coords",
)


def load_ntu_classes(ntu_dir: Path) -> tuple[Any, Any]:
    ntu_str = str(Path(ntu_dir).resolve())
    if ntu_str not in sys.path:
        sys.path.insert(0, ntu_str)
    from transformer import AlphaQubitV2, FullMapper

    return AlphaQubitV2, FullMapper


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_layout_key(k: str) -> bool:
    return k.split(".")[-1] in LAYOUT_BUFFERS


def load_ntu_model(
    alphaqubit_cls: Any, mapper: Any, ckpt_path: Path, device: str, *, d_model: int = 512, n_heads: int = 8
) -> tuple[nn.Module, dict]:
    """Build the model for ``mapper``'s layout and load every learnable tensor, or raise.

    Returns the model and a load report (key counts, checkpoint hash) for the result file.
    """
    model = alphaqubit_cls(mapper, d_model=d_model, n_heads=n_heads).to(device)
    # The HF checkpoint is a pickled dict and needs weights_only=False. We pin its sha256 in the
    # result file; only load files whose hash you have checked.
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt.get("model_state", ckpt) if isinstance(ckpt, dict) else ckpt
    cleaned = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in state.items()}
    learnable = {k: v for k, v in cleaned.items() if not _is_layout_key(k)}
    missing, unexpected = model.load_state_dict(learnable, strict=False)
    missing_nonbuffer = [k for k in missing if not _is_layout_key(k)]
    unexpected_nonbuffer = [k for k in unexpected if not _is_layout_key(k)]
    report = {
        "checkpoint": Path(ckpt_path).name,
        "checkpoint_sha256": sha256(Path(ckpt_path)),
        "upstream_commit": NTU_COMMIT,
        "tensors_in_checkpoint": len(cleaned),
        "learnable_loaded": len(learnable) - len(unexpected),
        "missing_total": len(missing),
        "missing_nonbuffer": len(missing_nonbuffer),
        "unexpected_nonbuffer": len(unexpected_nonbuffer),
        "parameters": int(sum(p.numel() for p in model.parameters())),
    }
    if missing_nonbuffer or unexpected_nonbuffer:
        raise RuntimeError(
            f"checkpoint {ckpt_path} did not load cleanly: missing={missing_nonbuffer[:5]} "
            f"unexpected={unexpected_nonbuffer[:5]}"
        )
    print(f"loaded {Path(ckpt_path).name}: {report}", flush=True)
    return model, report


def layout_tensors(model: nn.Module, mapper: Any) -> dict[str, Any]:
    """Buffers and sizes that make ``model`` decode circuits with ``mapper``'s round count."""
    mi = mapper.mapping_info
    if mi.num_z != model.num_z or mi.num_x != model.num_x:
        raise ValueError("layout swap only changes the number of rounds, not the distance")
    dev = next(model.parameters()).device
    return {
        "num_t": mi.num_t,
        "rounds": mi.rounds,
        "gather_z": mi.gather_z.to(dev),
        "valid_z": mi.valid_z.view(mi.num_t, mi.num_z).to(dev),
        "z_hint_neighbors": mi.z_hint_neighbors.to(dev),
        "gather_x": mi.gather_x.to(dev),
        "valid_x": mi.valid_x.view(mi.num_t, mi.num_x).to(dev),
        "x_hint_neighbors": mi.x_hint_neighbors.to(dev),
    }


def use_layout(model: nn.Module, layout: dict[str, Any]) -> None:
    """Point ``model`` at another round count (same distance). Spatial tables are unchanged."""
    model.num_t = layout["num_t"]
    model.rounds = layout["rounds"]
    for k in ("gather_z", "valid_z", "z_hint_neighbors", "gather_x", "valid_x", "x_hint_neighbors"):
        model._buffers[k] = layout[k]


def final_logits(out: torch.Tensor) -> torch.Tensor:
    """AlphaQubitV2 returns [B] in eval mode and [B, num_t] in train mode; the answer is the last step."""
    if out.dim() == 1:
        return out
    if out.dim() == 2:
        return out[:, -1]
    raise ValueError(f"unexpected output shape {tuple(out.shape)}")


@torch.no_grad()
def predict_logits(model: nn.Module, det: np.ndarray, *, batch: int, device: str, amp: bool = False) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(det), batch):
        x = torch.from_numpy(det[i : i + batch].astype(np.float32)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device.startswith("cuda")):
            logits = final_logits(model(x))
        out.append(logits.float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)
