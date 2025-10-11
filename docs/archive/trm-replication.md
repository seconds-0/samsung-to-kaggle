**TRM Replication Plan**
- **Goal:** Integrate Samsung TinyRecursiveModels (TRM) into our Kaggle ARC-AGI-2 pipeline. Train a checkpoint, package weights+code as Kaggle datasets, and switch our kernel from the baseline to TRM inference.

**Repo Summary**
- **Path:** `trm_repo` (cloned from `SamsungSAILMontreal/TinyRecursiveModels`, MIT licensed)
- **Key files:**
  - `pretrain.py`: training + evaluation harness (Hydra + PyTorch).
  - `dataset/build_arc_dataset.py`: builds ARC datasets with augmentation into `data/...`.
  - `evaluators/arc.py`: aggregates TRM predictions into Kaggle `submission.json`-style outputs.
  - `models/recursive_reasoning/trm*.py`: TRM architectures (PyTorch, rotary pos enc, ACT-style halting).
  - `kaggle/combined/*json`: bundled ARC-AGI data (training/eval/eval2/concept). Used to build `data/...`.
  - `requirements.txt`: core deps (torch, hydra-core, omegaconf, pydantic, numba, einops, triton, etc.).

**What We Already Have**
- Baseline Kaggle pipeline and kernel that produce a valid `submission.json`.
- `trm_repo` checked into this workspace for inspection and local use.

**Replication Strategy**
- We aim to match the paper’s ARC-AGI-2 setup and export a TRM checkpoint usable in a Kaggle offline kernel (internet off).

1) Build ARC Datasets (local)
- ARC-AGI-2 (evaluation2 as test):
  - `python -m dataset.build_arc_dataset \
      --input-file-prefix trm_repo/kaggle/combined/arc-agi \
      --output-dir data/arc2concept-aug-1000 \
      --subsets training2 evaluation2 concept \
      --test-set-name evaluation2`
- Notes:
  - Produces `data/arc2concept-aug-1000/{train,test}/...` plus `identifiers.json` and `test_puzzles.json`.
  - Do not mix ARC-AGI-1 eval with ARC-AGI-2 training (repo warns about leakage).

2) Train TRM (local/GPU)
- Example (single-node, 4 GPUs, TRM default arch):
  - `torchrun --nproc-per-node 4 --rdzv_backend=c10d --rdzv_endpoint=localhost:0 pretrain.py \
     arch=trm data_paths="[data/arc2concept-aug-1000]" \
     arch.L_layers=2 arch.H_cycles=3 arch.L_cycles=6 \
     +run_name=pretrain_att_arc2concept ema=True`
- Lighter/faster variants:
  - Reduce `hidden_size`, `L_cycles`, and/or turn on `arch.mlp_t=True` to remove attention for initial checkpoints.
- Output:
  - Checkpoints under `checkpoints/...` if `checkpoint_path` is set (can be passed via Hydra or env). The model loader in `pretrain.py` supports loading a checkpoint via `load_checkpoint=...` and will reshape `puzzle_emb` if num identifiers differ.

3) Evaluate + Produce submission.json (local)
- Use `pretrain.py` eval loop with the ARC evaluator:
  - Set config to include `evaluators: - name: arc@ARC` and `eval_save_outputs` if you want to persist batch preds.
  - The evaluator writes `submission.json` under `checkpoint_path/evaluator_ARC_step_<N>/submission.json`.
- Single-process inference is supported; distributed disabled is fine for a quick check.

4) Package for Kaggle
- We need two Kaggle datasets:
  - Code: `seconds0/trm-arc2-code-v2`
    - Contents:
      - `kaggle_trm_code/infer_trm_arc.py` (inference wrapper that:
        - Reads `/kaggle/input/arc-prize-2025/arc-agi_test-challenges.json`.
        - Loads TRM weights from the weights dataset.
        - Tokenizes inputs to 30x30 seq with EOS framing (as in the dataset builder) and runs TRM to predict outputs.
        - Emits two attempts per test input and writes `/kaggle/working/submission.json`.)
      - A minimal vendor of TRM modules required for inference (PyTorch-only):
        - `models/recursive_reasoning/trm.py`, `models/layers.py`, `models/common.py`.
        - Avoid `hydra`, `wandb`, `numba` by not importing training/eval harnesses. If `einops` is missing in Kaggle, we’ll vendor a minimal `einops.rearrange` or use the MLP variant (`arch.mlp_t=True`) for no-attention inference.
      - LICENSE + README noting origin and MIT license from Samsung.
  - Weights: `seconds0/trm-arc2-weights-v1`
    - Contents:
      - `weights/model_step_XXXXX.pt` (or `.safetensors`).
      - `weights/config.json` capturing exact config used (hidden_size, cycles, layers, pos enc, puzzle_emb_ndim, vocab_size=12, seq_len=900, halt_max_steps, etc.).
      - README with training/eval info and license.

5) Update Kernel
- Attach both datasets (`trm-arc2-code-v2`, `trm-arc2-weights-v1`) to our kernel.
- Use `kaggle_kernel_trm/trm_arc2_infer.py` to import and run `infer_trm_arc.main()` with internet off, GPU on.
- Verify it writes a valid `submission.json` and “Submit to Competition”.

**Design Choices for Kaggle Offline**
- **No Hydra/numba:** The inference wrapper avoids hydra/numba/wandb and uses plain PyTorch.
- **Attention dependency (einops):**
  - Preferred: include a tiny local `einops.rearrange` shim for the two used permutations.
  - Alternate: run with `arch.mlp_t=True` to remove attention (works but may affect quality).
- **Puzzle embeddings:**
  - If the checkpoint was trained with `puzzle_emb_ndim>0`, we keep it in the config and set all unseen Kaggle puzzles to `blank_identifier_id=0`. The TRM loader already handles reshaping the embedding table when num identifiers differ.
  - If we train a “simplified” checkpoint, set `puzzle_emb_ndim=0` to remove this dependency entirely.

**Quick-Start Commands (local)**
- Build ARC-AGI-2 data:
  - `python -m dataset.build_arc_dataset --input-file-prefix trm_repo/kaggle/combined/arc-agi --output-dir data/arc2concept-aug-1000 --subsets training2 evaluation2 concept --test-set-name evaluation2`
- Train (1 GPU, small model for smoke test):
  - `python pretrain.py arch=trm arch.hidden_size=256 arch.num_heads=4 arch.L_layers=1 arch.H_cycles=2 arch.L_cycles=3 data_paths="[data/arc2concept-aug-1000]" +run_name=smoke_arc2 ema=False`
- Eval to produce `submission.json`:
  - Add `evaluators: - name: arc@ARC` to config or pass via CLI, set `checkpoint_path=checkpoints/smoke_arc2`, then run eval cycle. The evaluator writes `submission.json` under the checkpoint directory.

**Next Steps**
- Train a usable checkpoint (we can start with a smaller model to validate end-to-end, then scale up).
- Package and publish Kaggle Code + Weights datasets.
- Switch the kernel to TRM inference and submit.

If you want, I can start by wiring the inference wrapper and a minimal vendor of TRM layers into `kaggle_trm_code/` so the Kaggle integration is ready once weights exist.

