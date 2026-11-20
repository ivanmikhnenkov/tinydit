#!/usr/bin/env bash
# scripts/box_setup.sh [models dir]: what the pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime image needs before
# training, run once from the repo root:
#   - gcc: torch.compile (inductor/triton) builds small C helpers and fails without a compiler;
#   - the Python packages the image lacks (open_clip and pytorch-fid only for scoring snapshots with tinydit.evalckpt,
#     whose models come from `python scripts/fetch_metric_models.py`);
#   - the frozen models: flan-t5-base (text encoder), the FLUX.2 autoencoder and the 256 px TinyDiT weights,
#     into <models dir> (default out/models), laid out as train.py expects (t5/, flux2/, tinydit256/).
# The training cache (out/cache/<name>/, notes/CONTRACTS.md) comes separately.
set -eu
M=${1:-out/models}
apt-get update -qq >/dev/null && apt-get install -y -qq gcc rsync curl >/dev/null
pip install -q --break-system-packages "transformers>=4.57" "diffusers>=0.36" "safetensors>=0.5" "sentencepiece>=0.2" \
    "pillow>=11" "scipy>=1.11" "open_clip_torch>=2.24" "pytorch-fid>=0.3" "pyarrow>=19"
g() { [ -s "$2" ] || curl -sL --fail --retry 3 -o "$2" "$1"; }
mkdir -p $M/t5 $M/flux2 $M/tinydit256
T5=https://huggingface.co/google/flan-t5-base/resolve/main
for f in config.json spiece.model tokenizer.json special_tokens_map.json tokenizer_config.json model.safetensors; do g $T5/$f $M/t5/$f; done
R=https://huggingface.co/ivanmikhnenkov/tinydit-256/resolve/main
g $R/vae/config.json $M/flux2/config.json; g $R/vae/diffusion_pytorch_model.safetensors $M/flux2/diffusion_pytorch_model.safetensors
for f in model.safetensors stats.json config.json; do g $R/$f $M/tinydit256/$f; done
which gcc
python -c "import torch, transformers, diffusers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count(), 'GPUs |', 'transformers', transformers.__version__, 'diffusers', diffusers.__version__)"
python - "$M" <<'EOF'
import sys
from safetensors.torch import load_file
sys.path.insert(0, "src")
from tinydit.model import TinyDiT, CONFIGS
m = TinyDiT(latent_ch=32, ctx_dim=768, **CONFIGS["run1"])
m.load_state_dict({k: v.float() for k, v in load_file(f"{sys.argv[1]}/tinydit256/model.safetensors").items()}, strict=True)
print(f"256 px weights load strictly: {m.n_params() / 1e6:.1f}M params")
EOF
du -sh $M/*
