#!/usr/bin/env bash
# Self-contained E6 NTU fine-tuning job for a fresh Colab GPU VM (e.g. `colab run` on an L4).
# Fetches everything itself: this repo (public), the NTU code at the pinned commit, the public
# d7.pth checkpoint from Hugging Face, and three Willow d7 Z folders from Zenodo 13273331.
# Results are printed between BEGIN/END markers so the caller's log holds them.
# Usage: bash colab_finetune.sh [repo-branch] [epochs] [seeds] [controls] [label] [extra finetune_ntu.py flags]
#   seeds: space-separated, e.g. "0 1 2"; controls: first|none.
# With a label other than the default, best weights and test/val logits go to $W/save-LABEL
# and are packed into $W/LABEL-outputs.tgz for download.
set -euo pipefail
BRANCH="${1:-main}"
EPOCHS="${2:-3}"
SEEDS="${3:-0 1 2}"
CONTROLS="${4:-first}"
LABEL="${5:-d7-z-r10-fixed}"
EXTRA="${6:-}"
NTU_COMMIT=9048933179a5a515453e54f2ca3a6f12e3206897
CKPT_SHA=b471a07ef5b4cd6a924bc953ffeedccd53b29e19d5d78c2172dda2a339324b13
W=/content/e06
mkdir -p "$W" && cd "$W"
nvidia-smi --query-gpu=name,memory.total --format=csv

pip install -q stim pymatching huggingface_hub
[ -d quantum ] || git clone -q --depth 1 -b "$BRANCH" https://github.com/chuck-quypto/quantum.git
if [ ! -d ntu-decoder ]; then
  git clone -q https://github.com/GrahamYan/ntu-decoder.git
  git -C ntu-decoder checkout -q "$NTU_COMMIT"
fi
python - <<'EOF'
import shutil
from huggingface_hub import hf_hub_download
shutil.copy(hf_hub_download("Dreamworldsmile/ntu-surface-code-decoder", "surface/d7.pth"), "/content/e06/d7.pth")
EOF
echo "$CKPT_SHA  d7.pth" | sha256sum -c -

ZIP=google_105Q_surface_code_d3_d5_d7.zip
if [ ! -d willow ]; then
  curl -sSL -o "$ZIP" "https://zenodo.org/records/13273331/files/$ZIP?download=1"
  mkdir -p willow
  for r in r10 r13; do
    unzip -q "$ZIP" "*d7_at_q6_7/Z/$r/*" -d willow
  done
  rm -f "$ZIP"
fi
D7=$(dirname "$(find willow -type d -path '*d7_at_q6_7/Z/r10' | head -1)")
ls "$D7"

cd quantum
export PYTHONPATH="$PWD"
python experiments/e06-willow-finetune/finetune_ntu.py \
  --folder "$D7/r10" --extra-folders "$D7/r13" \
  --ckpt "$W/d7.pth" --ntu-dir "$W/ntu-decoder/codes/Surface" \
  --epochs "$EPOCHS" --lr 2e-5 --batch 64 --eval-batch 512 --seeds $SEEDS --controls "$CONTROLS" \
  --ckpt-dir "$W/ckpt-$LABEL" --out "$W/willow-r10-ntu-$LABEL.json" \
  --save-dir "$W/save-$LABEL" --label "$LABEL" --no-ledger $EXTRA
cp "$W/willow-r10-ntu-$LABEL.json" "$W/save-$LABEL/"
tar -C "$W" -czf "$W/$LABEL-outputs.tgz" "save-$LABEL"
echo "=====BEGIN_RESULT_JSON====="
cat "$W/willow-r10-ntu-$LABEL.json"
echo "=====END_RESULT_JSON====="
