TRM ARC‑AGI‑2 Inference Code (Minimal)

This dataset contains a minimal, offline‑friendly inference entrypoint for ARC Prize 2025.

Status
- v1 provides a baseline solver that:
  - Reads the competition input at `/kaggle/input/arc-prize-2025/arc-agi_test-challenges.json`.
  - Produces exactly two predictions per test case.
  - Writes `/kaggle/working/submission.json` in the required format.
- v2 adds `infer_trm_arc.py`, which attempts TRM inference if a weights dataset is attached; otherwise it falls back to the baseline.

Usage (in a Kaggle Kernel)
- Add this dataset as a source and run a script that does:
  ```python
  import sys
  # Prefer v2 (TRM) then v1 (baseline)
  for p in ['/kaggle/input/seconds0/trm-arc2-code-v2', '/kaggle/input/seconds0/trm-arc2-code-v1']:
      if p not in sys.path and os.path.exists(p):
          sys.path.append(p)
  try:
      import infer_trm_arc as entry
  except Exception:
      import infer_arc as entry
  entry.main()
  ```

Output
- Generates `/kaggle/working/submission.json` with the following structure:
  ```json
  {
    "task_id_1": [
      {"attempt_1": [[...], ...], "attempt_2": [[...], ...]},
      {"attempt_1": [[...], ...], "attempt_2": [[...], ...]}
    ],
    "task_id_2": [ ... ]
  }
  ```

Notes
- Kaggle code competitions currently require the final submit click from the notebook UI.
- TRM activation: attach a weights dataset (e.g., `seconds0/trm-arc2-weights-v1`) or set `TRM_WEIGHTS_DIR=/kaggle/input/<your-weights-dataset>/weights` in the environment. If no weights are found, the script falls back to the baseline.

