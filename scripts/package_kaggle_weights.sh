#!/usr/bin/env bash
set -euo pipefail

# Package a TRM checkpoint into a Kaggle-compatible weights dataset folder.
# Usage: scripts/package_kaggle_weights.sh <checkpoint_file> <output_dir>

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <checkpoint_file> <output_dir>" >&2
  exit 1
fi

CKPT="$1"            # e.g., checkpoints/step_100000
OUT_DIR="$2"          # e.g., kaggle_trm_weights

mkdir -p "$OUT_DIR/weights"

# 1) Copy checkpoint
cp -v "$CKPT" "$OUT_DIR/weights/model.pt"

# 2) Emit a minimal config.json (edit as needed to match training)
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

