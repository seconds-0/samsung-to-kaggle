# Repository Guidelines

## Project Structure & Module Organization
- `trm_repo/`: Upstream TRM training code (Hydra configs under `config/`, datasets under `dataset/`, models under `models/`). Treat as vendor; avoid broad refactors.
- `kaggle_trm_code/`: Offline inference dataset for Kaggle (`infer_trm_arc.py`, baseline `infer_arc.py`, minimal vendor TRM in `trm_vendor/`).
- `kaggle_kernel_trm/`: Kaggle kernel entry (`trm_arc2_infer.py`) and metadata.
- `scripts/`: Helper scripts (`train_trm_arc2.sh`, `package_kaggle_weights.sh`, `monitor_dashboard.py`, `monitor_web.py`).
- `docs/`: How‑to guides (`full-training-guide.md`, `trm-replication.md`).
  - Note: Keep `docs/trm-arc2-implementation.md` (WIP paper) up to date. Whenever there is meaningful progress (checkpoints, evaluation, timing, configuration changes), append entries to its Results section with W&B links, hashes, and timing.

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
- Monitor training (terminal dashboard):
  - `python3 scripts/monitor_dashboard.py` (curses UI with live GPU/CPU metrics, color-coded utilization bars)
- Monitor training (web dashboard):
  - `python3 scripts/monitor_web.py --serve --port 8000` (browser UI at http://localhost:8000/trm_dashboard.html)
  - Both tools use read-only kubectl commands; update `MASTER_POD` and `WORKER_POD` variables if pod names change

## Coding Style & Naming Conventions
- Python (4‑space indent, type hints encouraged). Keep changes minimal and focused.
- File/vars: `snake_case`; Hydra overrides like `arch.hidden_size=512`.
- Do not reformat or mass‑rename files in `trm_repo/` without necessity. Preserve MIT license in vendor code.

## Testing Guidelines
- No formal test suite. Use smoke training (1–2 steps) and local inference to validate changes.
- Verify `submission.json` shape: two attempts per test input; values in 0–9; deterministic run name via `+run_name=...` when needed.

## Big Run Readiness

- Reproducibility:
  - Vendor fixed: All `nn.Buffer(...)` replaced with `register_buffer(...)` in `trm_repo/`.
  - Optimizer wiring fixed: sparse embedding optimizer receives `[local_weights, local_ids, weights]`.
  - Hotpatch removed from all Kubernetes jobs — do not rely on runtime code edits.
  - Pin upstream TRM commit in jobs (already configured in `jobs/trm-*.yaml`).
- Minimal env:
  - Disable compile: `DISABLE_COMPILE=1` for smoke tests.
  - WANDB off unless needed: `WANDB_DISABLED=true`.

### Documentation Maintenance

- After any meaningful progress, update `docs/trm-arc2-implementation.md` Results with:
  - Run identifiers (W&B URL, run name), checkpoint paths and SHA256
  - Evaluator outputs (submission.json path + hash)
  - Timing/throughput and significant configuration adjustments

### Smoke Test Sequence (≈5 min each)

1) Local CPU smoke
   - `cd /path/to/repo`
   - `DISABLE_COMPILE=1 WANDB_DISABLED=true python3 trm_repo/pretrain.py arch=trm data_paths="[data/arc2-smoke]" epochs=1 eval_interval=1 arch.hidden_size=64 arch.num_heads=4 arch.L_layers=1 arch.H_cycles=1 arch.L_cycles=1 arch.puzzle_emb_ndim=0 arch.puzzle_emb_len=0 arch.forward_dtype=float32 +run_name=smoke`

2) Single‑GPU smoke on cluster
   - Apply a 1‑GPU Job (see `jobs/` — use a single‑GPU variant or set `nproc-per-node=1`, requests/limits `nvidia.com/gpu: 1`).
   - Verify dataset builds (2 files), training starts, logs a step.

3) Single‑node smoke (multi‑GPU)
   - `jobs/trm-smoke-test.yaml` (adjust GPUs as needed). Start with 2–4 GPUs.

4) Dual‑node smoke (16 GPUs)
   - `jobs/trm-smoke-test-coreweave.yaml` (Service + master/worker). Confirms rendezvous + NCCL.

5) Optional: Puzzle‑embedding smoke
   - Run with `arch.puzzle_emb_ndim>0` to exercise the sparse embedding optimizer path.

## Commit & Pull Request Guidelines
- Commits: concise, imperative. Prefix with `feat:`, `fix:`, `docs:`, `refactor:`, `chore:`.
- PRs: include summary, key commands used, sample outputs (paths like `checkpoints/.../submission.json`). Avoid mixing refactors with functional changes.

## Security & Configuration Tips
- Default to offline/air‑gapped assumptions (Kaggle). Set `WANDB_DISABLED=true` unless explicitly logging.
- For CUDA builds (adam‑atan2), ensure devel images and set `TORCH_CUDA_ARCH_LIST` appropriately.

## Agent Communication Guidelines

When interacting with users, follow these principles to ensure clarity and effective collaboration:

- Write in full, complete sentences. Avoid fragments or overly terse replies.
- Explain options in detail. For each option, describe trade‑offs, risks, prerequisites, expected outcomes, and when to choose it.
- Make a clear recommendation. When offering to do something, state your recommended path, its priority (e.g., High/Medium/Low), and the rationale behind that priority.
- Set expectations. Include estimated effort or timing, any assumptions, and what success looks like.
- Provide a sensible default. If multiple options exist, propose a default choice you will take unless the user requests otherwise.
- Summarize next steps. Close with concrete actions you can take immediately and ask for confirmation when appropriate.

## Tooling & Permissions

### GitHub CLI (gh) Authorization

You are authorized to use the GitHub CLI (`gh`) for this repository and its associated organization, subject to the guardrails below. Use it to authenticate, manage releases, trigger workflows, and publish container images to GHCR.

- Allowed actions:
  - Authenticate with `gh auth login` (browser or device code) or via `GH_TOKEN`/`GITHUB_TOKEN` in CI.
  - Push container images to GHCR using a token from `gh auth token` with `docker login ghcr.io`.
  - Manage and query repo state: `gh repo view`, `gh pr`, `gh release`, `gh api`, `gh workflow run`.
  - Publish and manage GHCR packages (visibility, tags, digests) for deployment.

- Guardrails:
  - Do not print or log tokens or secrets. Never echo secret values in plaintext logs.
  - Ask for confirmation before destructive changes (e.g., deleting releases/packages, retagging production images, force-pushing).
  - Prefer least-privilege tokens (repo/package scoped). Use `--repo <owner>/<repo>` to avoid accidental cross-repo operations.
  - Pin deploys by digest when possible and record the pin in job configs.

- Common commands (examples):
  - `gh auth login` (interactive login)
  - `echo "$(gh auth token)" | docker login ghcr.io -u <USER> --password-stdin`
  - `docker buildx build --platform linux/amd64 -t ghcr.io/<org>/trm-train:sha-$(git rev-parse --short HEAD) . --push`
  - `gh release create vX.Y.Z --notes "Release notes" --title "TRM vX.Y.Z"`
  - `gh workflow run build-image.yml` (trigger CI image build)

Default posture: prefer using CI (GitHub Actions) for repeatable builds and pushes; use local `gh` for emergency or ad‑hoc operations where appropriate.
