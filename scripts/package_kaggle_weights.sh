#!/usr/bin/env bash
set -euo pipefail

# Package a TRM checkpoint into a Kaggle-compatible weights dataset folder.
# Usage: scripts/package_kaggle_weights.sh <checkpoint_file> <output_dir>

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <checkpoint_file> <output_dir>" >&2
  exit 1
fi

CKPT="$1"            # e.g., checkpoints/run_X/step_100000
OUT_DIR="$2"          # e.g., kaggle_trm_weights

mkdir -p "$OUT_DIR/weights"

# 1) Copy checkpoint
cp -v "$CKPT" "$OUT_DIR/weights/model.pt"

# 2) Emit a config.json derived from saved training config if available
CKPT_DIR="$(dirname "$CKPT")"
CFG_YAML="$CKPT_DIR/all_config.yaml"
if [[ -f "$CFG_YAML" ]]; then
  python3 - "$CFG_YAML" > "$OUT_DIR/weights/config.json" << 'PY'
import json, sys, yaml
cfg_path = sys.argv[1]
cfg = yaml.safe_load(open(cfg_path))
# Extract core arch settings (fallbacks are sensible defaults)
arch = cfg.get('arch', {})
hidden_size = arch.get('hidden_size', 512)
num_heads = arch.get('num_heads', 8)
L_layers = arch.get('L_layers', 2)
H_cycles = arch.get('H_cycles', 3)
L_cycles = arch.get('L_cycles', 6)
puzzle_emb_ndim = arch.get('puzzle_emb_ndim', 0)
puzzle_emb_len = arch.get('puzzle_emb_len', 16)
forward_dtype = arch.get('forward_dtype', 'bfloat16')
# Dataset‑derived constants
seq_len = 30*30
vocab_size = 12
out = {
  "batch_size": 1,
  "seq_len": seq_len,
  "puzzle_emb_ndim": int(puzzle_emb_ndim or 0),
  "num_puzzle_identifiers": 1,
  "vocab_size": vocab_size,
  "H_cycles": int(H_cycles),
  "L_cycles": int(L_cycles),
  "H_layers": 0,
  "L_layers": int(L_layers),
  "hidden_size": int(hidden_size),
  "expansion": 4,
  "num_heads": int(num_heads),
  "pos_encodings": "rope",
  "rms_norm_eps": 1e-5,
  "rope_theta": 10000.0,
  "halt_max_steps": 16,
  "halt_exploration_prob": 0.0,
  "forward_dtype": str(forward_dtype),
  "mlp_t": False,
  "puzzle_emb_len": int(puzzle_emb_len or 16),
  "no_ACT_continue": True,
}
json.dump(out, sys.stdout)
PY
else
  cat > "$OUT_DIR/weights/config.json" << 'JSON'
  {
    "batch_size": 1,
    "seq_len": 900,
    "puzzle_emb_ndim": 0,
    "num_puzzle_identifiers": 1,
    "vocab_size": 12,
    "H_cycles": 3,
    "L_cycles": 6,
    "H_layers": 0,
    "L_layers": 2,
    "hidden_size": 512,
    "expansion": 4,
    "num_heads": 8,
    "pos_encodings": "rope",
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "halt_max_steps": 16,
    "halt_exploration_prob": 0.0,
    "forward_dtype": "bfloat16",
    "mlp_t": false,
    "puzzle_emb_len": 16,
    "no_ACT_continue": true
  }
JSON
fi

# 3) Kaggle dataset metadata (fill in your username/slug later if publishing)
cat > "$OUT_DIR/dataset-metadata.json" << 'JSON'
{
  "title": "TRM ARC-AGI-2 Weights (prototype)",
  "id": "seconds0/trm-arc2-weights-v1",
  "licenses": [
    { "name": "mit" }
  ]
}
JSON

echo "Packaged weights into $OUT_DIR"
