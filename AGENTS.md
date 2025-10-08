# Repository Guidelines

## Project Structure & Module Organization
- `trm_repo/`: Upstream TRM training code (Hydra configs under `config/`, datasets under `dataset/`, models under `models/`). Treat as vendor; avoid broad refactors.
- `kaggle_trm_code/`: Offline inference dataset for Kaggle (`infer_trm_arc.py`, baseline `infer_arc.py`, minimal vendor TRM in `trm_vendor/`).
- `kaggle_kernel_trm/`: Kaggle kernel entry (`trm_arc2_infer.py`) and metadata.
- `scripts/`: Helper scripts (`train_trm_arc2.sh`, `package_kaggle_weights.sh`).
- `docs/`: How‑to guides (`full-training-guide.md`, `trm-replication.md`).

## Build, Test, and Development Commands
- Build ARC‑AGI‑2 data:
  - `python -m trm_repo.dataset.build_arc_dataset --input-file-prefix trm_repo/kaggle/combined/arc-agi --output-dir data/arc2concept-aug-1000 --subsets training2 evaluation2 concept --test-set-name evaluation2`
- Smoke train (CPU):
  - `DISABLE_COMPILE=1 WANDB_DISABLED=true python trm_repo/pretrain.py arch=trm data_paths="[data/arc2-smoke]" epochs=1 eval_interval=1 arch.hidden_size=64 arch.num_heads=4 arch.L_layers=1 arch.H_cycles=1 arch.L_cycles=1 arch.puzzle_emb_ndim=0 arch.puzzle_emb_len=0 arch.forward_dtype=float32 +run_name=smoke`
- Full train (example, 4×GPU):
  - `torchrun --nproc-per-node 4 trm_repo/pretrain.py arch=trm data_paths="[data/arc2concept-aug-1000]" arch.L_layers=2 arch.H_cycles=3 arch.L_cycles=4 +run_name=pretrain_att_arc2concept ema=True +checkpoint_path=checkpoints/trm_arc2_run1`
- Package weights for Kaggle:
  - `bash scripts/package_kaggle_weights.sh checkpoints/.../step_N kaggle_trm_weights`
- Local TRM inference:
  - `python kaggle_trm_code/infer_trm_arc.py data/arc2concept-aug-1000/test_puzzles.json kaggle_trm_weights/weights submission.json`

## Coding Style & Naming Conventions
- Python (4‑space indent, type hints encouraged). Keep changes minimal and focused.
- File/vars: `snake_case`; Hydra overrides like `arch.hidden_size=512`.
- Do not reformat or mass‑rename files in `trm_repo/` without necessity. Preserve MIT license in vendor code.

## Testing Guidelines
- No formal test suite. Use smoke training (1–2 steps) and local inference to validate changes.
- Verify `submission.json` shape: two attempts per test input; values in 0–9; deterministic run name via `+run_name=...` when needed.

## Commit & Pull Request Guidelines
- Commits: concise, imperative. Prefix with `feat:`, `fix:`, `docs:`, `refactor:`, `chore:`.
- PRs: include summary, key commands used, sample outputs (paths like `checkpoints/.../submission.json`). Avoid mixing refactors with functional changes.

## Security & Configuration Tips
- Default to offline/air‑gapped assumptions (Kaggle). Set `WANDB_DISABLED=true` unless explicitly logging.
- For CUDA builds (adam‑atan2), ensure devel images and set `TORCH_CUDA_ARCH_LIST` appropriately.
