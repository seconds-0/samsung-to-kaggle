# Premortem: If the Puzzle-Embeddings Ablation Fails

Status: Draft (2025-10-11)
Owner: Seconds‑0 (Domus Magna Inc.)
Scope: What we do next if `arch.puzzle_emb_ndim=0` ablation still yields 0% ARC pass@K and/or training collapse.

## Objective

- Rapidly isolate root cause after a failed ablation.
- Align implementation to the paper and upstream repo with minimal drift.
- Design high‑signal, low‑cost follow‑ups that either restore learning or conclusively pinpoint the blocker.

## Failure Definition (Ablation)

- All `ARC/pass@K` remain 0.0 across evaluators during the 1‑hour job.
- `train/exact_accuracy` collapses toward 0% or never rises above ~5–10%.
- Halting saturates at `halt_max_steps` (16) on eval with no variation.

## Hypotheses (beyond puzzle embeddings)

- H1: Training collapse due to halting dynamics or ACT losses (no_ACT_continue, exploration, halt head calibration).
- H2: Config drift from paper’s working settings (cycles, LR schedule, dtype, compile, EMA, batch scaling).
- H3: Optimization specifics (AdamATan2 vs Adam; BF16 precision; LR warmup/decay; weight decay values).
- H4: Data pipeline subtleties (augmentation, split mapping, label framing/cropping interplay, evaluation aggregation assumptions).
- H5: Vendor code drift or unintended edits (minor changes that alter behavior vs upstream).

## Paper/Repo Alignment Checklist

Use this to eliminate config drift. Derived from `trm_repo/README.md` and `config/arch/trm.yaml`.

- Model shape
  - H/L cycles: Paper suggests `H_cycles=3`, `L_cycles=4` for ARC‑AGI; verify we use exactly this.
  - Layers: `L_layers=2` (H_layers unused/0); confirm unchanged.
  - Hidden/heads/expansion: `hidden_size=512`, `num_heads=8`, `expansion=4`.
  - Pos encodings: `rope` (match repo default).
- Halting
  - `halt_max_steps=16` (eval uses max steps by design).
  - `halt_exploration_prob=0.1` during training; consider 0.0 ablation.
  - `no_ACT_continue=True` (matches repo comments); consider toggling off in an ablation.
- Dtype and compile
  - `forward_dtype=bfloat16`. Consider `float32` ablation to rule out precision issues.
  - Compile disabled (`DISABLE_COMPILE=1`) initially; OK.
- Loss/optimizer
  - Loss head: `stablemax_cross_entropy` (repo default).
  - AdamATan2 present? If missing, we fallback to Adam (acceptable). Try forcing pure Adam to rule out extension diff.
  - EMA: default off; if used, confirm it’s not masking good weights. Try `ema=False` ablation.
- LR schedule
  - Warmup steps: 2000.
  - `lr_min_ratio=1.0` → constant LR. Consider decay (`0.0–0.1` min ratio) ablation.
- Batch/eval cadence
  - `global_batch_size=768` across 16 GPUs (48/GPU) is reasonable.
  - `eval_interval` (epochs per eval) must divide `epochs`. For ablations we use `200`; for production, use ~800–1000 (fast feedback) or 5000 (paper‑like).
- Dataset
  - Build with `training2, evaluation2, concept`; `test_set_name=evaluation2`.
  - Confirm both `dataset.json` and top‑level `test_puzzles.json`/`identifiers.json` exist.

## Code Drift Audit (vs upstream)

- Evaluation context: Our jobs sometimes sed `inference_mode → no_grad` to avoid in‑place issues during distributed gather. Functionally equivalent for metrics.
- Buffers: Verified `register_buffer(...)` usage across model; OK.
- Sparse embedding optimizer: expects `(local_weights, local_ids, weights)`; our wiring matches.
- Evaluator aggregation: votes by count then avg `q_halt` prob; consistent with current code.
- Action: Create a clean branch that vendors upstream TRM at the pinned commit and runs a minimal ARC‑AGI‑2 job unchanged. Compare metrics and artifacts to our run.

Suggested commands (one‑off):
- Run upstream vanilla with `arch.L_layers=2 arch.H_cycles=3 arch.L_cycles=4`, BF16, batch 768; identical data. Keep W&B enabled and checkpoint path separate.

## Next Experiments (if ablation fails)

Run in order of signal‑to‑cost.

1) Halting dynamics ablation (High)
- Set `arch.halt_exploration_prob=0.0` (remove exploration noise) and keep puzzle embeddings off.
- Toggle `no_ACT_continue=False` (enable Q‑continue loss) for one ablation; if unstable, revert.
- Reduce `halt_max_steps=8` to encourage earlier halts (smoke only).
- Success: `train/exact_accuracy` > 10–20%, non‑zero `ARC/pass@K`.

2) Precision/optimizer ablation (High)
- Force `arch.forward_dtype=float32` (training and eval) to rule out BF16 instability.
- Force optimizer to pure Adam (ignore AdamATan2), keep LR `1e-4`, betas `0.9/0.95`, wd `0.1`.
- Success: improved stability and non‑zero pass@K.

3) LR schedule ablation (Medium)
- Change `lr_min_ratio` from `1.0` to `0.1` (introduce cosine decay) and try warmup `4000`.
- Alternatively, halve batch (`global_batch_size=384`) to increase step count per epoch and test LR sensitivity.

4) Architectural micro‑variants (Medium)
- `arch.pos_encodings=learned` (with embed_pos) to decouple rope.
- Slightly adjust cycles: `H_cycles=3, L_cycles=6` and `H_cycles=1, L_cycles=4` (smoke only) to test sensitivity.

5) Reduced problem baselines (Medium)
- ARC‑AGI‑1 small run using the same pipeline; if it learns, pipeline is sound and ARC‑AGI‑2 specifics are to blame.
- Sudoku/Maze baselines (repo includes configs) to validate training loop convergence end‑to‑end.

6) Evaluator observability (Low→Medium)
- Set `eval_save_outputs=["inputs","preds","q_halt_logits"]`. Save/inspect a few eval batches.
- Add an offline scorer to compute Hamming/IoU proximity to labels to see if we’re “close but no exact match”.

## Instrumentation & Verification

- Enable W&B panels for `train/lm_loss`, `train/exact_accuracy`, `train/q_halt_accuracy`, `train/steps`.
- Print per‑eval mean/var of `q_halt_logits`, average halting steps, and fraction of sequences halted before `halt_max_steps` (on train only).
- Persist `all_config.yaml` and code snapshot per eval (already enabled).

## Paper Parity “Gold Run” (if a quick fix emerges)

- Config: `H=3, L=4, L_layers=2, hidden=512, heads=8, pos=rope, BF16`, batch 768, `eval_interval≈800`, `ema=True|False` (try both), constant LR or mild cosine decay.
- No puzzle embeddings (if ablation indicates they’re harmful), or reduced `puzzle_emb_ndim=64` as a middle ground.
- 2–3 day budget with checkpoints every eval, logs to W&B.

## Contact Protocol (Authors / Upstream)

- Prepare a concise bundle: `all_config.yaml`, 2–3 submission.json files, W&B links, plots of `exact_accuracy`, halting behavior, and LR schedule.
- Questions to ask:
  - Did your ARC‑AGI‑2 runs use puzzle embeddings? If yes, what dims/lr/wd?
  - What LR schedule and warmup worked best? Any BF16 gotchas?
  - Typical time-to-first non‑zero pass@K on ARC2?
  - Any halting settings critical to avoid saturation at max steps?

## Exit Criteria

- We consider the issue addressed when a run reaches non‑zero `ARC/pass@K` and maintains `train/exact_accuracy` > 10–20% without collapse for at least 3 eval cycles.
- If three consecutive targeted ablations fail to move pass@K from 0, prioritize upstream reproduction and author guidance before larger spends.

## Appendix: Commands (snippets)

- Disable exploration:
  ```
  arch.halt_exploration_prob=0.0
  ```
- Float32 training:
  ```
  arch.forward_dtype=float32 DISABLE_COMPILE=1
  ```
- Adam only (fallback ensured): ensure environment does NOT build `adam-atan2`.
- Save eval outputs (Hydra):
  ```
  eval_save_outputs="[inputs,preds,q_halt_logits]"
  ```

