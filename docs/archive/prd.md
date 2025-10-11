TRM → ARC Prize 2025 (Kaggle)
A rigor‑first, API‑driven, reproducible execution plan

0) Ground truth: constraints and success criteria

Competition constraints (must‑haves)
- Submissions are Kaggle Notebooks (code submissions). No internet at runtime. GPU/CPU runtime must be ≤ 12 hours. Output file must be named exactly submission.json. External data (e.g., pretrained weights) is allowed if freely & publicly available. Hardware target is L4x4 (~96 GB) when GPU is enabled.  [ARC Prize]
- Evaluation: For every test output of each task, you must output exactly two predictions (attempt_1, attempt_2). The score is the fraction of outputs for which any one of the two attempts exactly matches the hidden ground truth. Ordering must match the test inputs.  [ARC Prize]
- Competition links, semi‑private/private evaluation, leaderboard, and dates are covered on the ARC Prize pages.  [ARC Prize]

API-only nuance (important)
- ARC Prize 2025 is a code‑only competition. The practical flow is: push notebook/script via API → run on Kaggle → from the notebook’s Output, click Submit to Competition. Kaggle’s Public API supports creating/pushing notebooks and managing datasets; the final Submit action for code competitions is a UI step as of now. Automate everything up to a ready‑to‑submit run; the last click is in the UI unless Kaggle exposes a supported endpoint later.  [ARC Prize]

Success criteria
- Publish pretrained TRM weights as a public Kaggle Dataset.
- Push a Kaggle Notebook/Script that loads the vendored TRM code + weights and the ARC Prize 2025 competition input; it writes /kaggle/working/submission.json in the exactly‑two‑attempt format, preserving order.
- Ensure runs complete on Kaggle (no internet) within the compute/time constraints.
- Produce a policy‑compliant output and submit from the notebook’s Output page.

1) Deliverables (artifacts)
- Public Kaggle Dataset: <you>/trm-arc2-weights-v1 (weights + README + dataset-metadata.json).  [GitHub]
- Public Kaggle Dataset: <you>/trm-arc2-code-v1 (vendored TRM inference code, infer_arc.py, optional offline wheels, README, dataset-metadata.json).  [GitHub]
- Kaggle Kernel (script or notebook): <you>/trm-arc2-kernel-v1 with kernel-metadata.json wiring: enable_gpu:true, enable_internet:false, competition_sources:["arc-prize-2025"], dataset_sources:[the two datasets above].  [GitHub]
- A passing kernel run that writes /kaggle/working/submission.json (required name) and optionally log.txt (timing/memory stats).

2) High‑level pipeline (agent phases)
- Bootstrap & credentials (local CI where the agent runs)
- Acquire/train TRM weights (offline), then publish as a Kaggle Dataset
- Author offline inference code (vendored TRM subset) and publish as a Kaggle Dataset
- Author and push the inference Notebook/Script and metadata
- Run on Kaggle with GPU; validate output format
- Submit from the notebook Output and track leaderboard; iterate

3) Detailed execution (with concrete commands)

Phase A — Bootstrap & environment
A1. Install Kaggle API & set credentials
```bash
python -m pip install --upgrade pip
pip install kaggle
# Place kaggle.json at ~/.kaggle/kaggle.json with strict perms
chmod 600 ~/.kaggle/kaggle.json
kaggle --version
```
- Kaggle documents pip install and credential setup.  [GitHub]

A2. Clone TRM repo locally for packaging
- You cannot rely on internet during Kaggle runs. Bundle only the minimal TRM inference‑time modules in a dataset.
- Repo: SamsungSAILMontreal/TinyRecursiveModels.  [GitHub]

A3. Pin environment (offline‑friendly)
- TRM README lists: Python 3.10, CUDA 12.x, specific Torch versions, and extra dep adam‑atan2.  [GitHub]
- On Kaggle: avoid non‑whitelisted installs at runtime; vendor pure‑Python code and ship offline wheels only if necessary (license permitting).

Phase B — Weights dataset: obtain, verify, publish (public)
B1. Use released weights (if available)
- If authors publish weights (repo releases/assets), download and verify checksums offline.  [GitHub]

B2. Or train offline and export
- Follow TRM README for ARC dataset build and training (H100 x4 suggested). Example commands (from README):
```bash
# Build ARC‑AGI‑2 dataset used for pretraining
python -m dataset.build_arc_dataset \
  --input-file-prefix kaggle/combined/arc-agi \
  --output-dir data/arc2concept-aug-1000 \
  --subsets training2 evaluation2 concept \
  --test-set-name evaluation2

# Train TRM (example)
torchrun --nproc-per-node 4 pretrain.py \
  arch=trm data_paths="[data/arc2concept-aug-1000]" \
  arch.L_layers=2 arch.H_cycles=3 arch.L_cycles=4 +run_name=pretrain_att_arc2 ema=True
```
- Expect multi‑day offline training; export a compact checkpoint (.pt or .safetensors).  [GitHub]

B3. Package & publish weights as Kaggle Dataset
Structure:
```
kaggle_trm_weights/
  weights/arc2_trm_7m_v1.safetensors   # or .pt
  README.md                            # provenance, license
  dataset-metadata.json
```
Metadata (dataset-metadata.json):
```json
{
  "title": "TRM Weights (ARC‑AGI‑2) v1",
  "id": "<your-username>/trm-arc2-weights-v1",
  "licenses": [{"name": "MIT"}],
  "resources": [
    {"path": "weights/arc2_trm_7m_v1.safetensors", "description": "Checkpoint"}
  ]
}
```
Create/version:
```bash
kaggle datasets init -p kaggle_trm_weights/
kaggle datasets create -p kaggle_trm_weights/ --public
# later updates:
kaggle datasets version -p kaggle_trm_weights/ -m "v2: better checkpoint"
```
- Kaggle API supports dataset create/version.  [Medium]

Phase C — Code dataset: offline inference code (public)
C1. Vendor the minimal TRM modules (subset; no training)
```
kaggle_trm_code/
  trm/                     # minimal vendored TRM modules (models, utils, io)
  infer_arc.py             # entrypoint; writes /kaggle/working/submission.json
  wheels/                  # optional: offline wheels (e.g., adam-atan2*.whl)
  README.md
  dataset-metadata.json
```

C2. infer_arc.py (no internet calls)
- Detect Kaggle input paths, e.g.:
  - /kaggle/input/arc-prize-2025/arc-agi_test-challenges.json (test)
  - /kaggle/input/arc-prize-2025/arc-agi_training-challenges.json (optional)
- Load TRM with weights from /kaggle/input/trm-arc2-weights-v1/weights/…
- For each test case, compute two outputs (attempt_1 deterministic; attempt_2 diversified) under time budget.
- Emit /kaggle/working/submission.json as a dict: task_id → list[ {attempt_1, attempt_2} ] in the exact order of test inputs.  [ARC Prize]
- Enforce time guards (stop early near 12h) and memory caps (fit ~96 GB). Use batching/streaming and GPU autocast where safe.

C3. Publish TRM code dataset
```bash
kaggle datasets init -p kaggle_trm_code/
# Edit dataset-metadata.json to include title/id/licenses/resources
kaggle datasets create -p kaggle_trm_code/ --public
```
- You’ll attach both code and weights datasets to the notebook via metadata.  [Medium]
- Why split code vs weights? Versioning and reuse without large uploads.

Phase D — Notebook/Script kernel + metadata
D1. Local kernel project layout
```
kaggle_kernel_trm/
  kernel-metadata.json
  trm_arc2_infer.py   # or .ipynb; scripts start faster
```

D2. trm_arc2_infer.py (shim)
- Add dataset paths to sys.path to import vendored TRM from code dataset (mounted under /kaggle/input/<owner>/<slug>/), then call infer_arc.main().
- Ensure final write: open('/kaggle/working/submission.json', 'w') …

D3. kernel-metadata.json (must‑have fields)
```json
{
  "id": "<your-username>/trm-arc2-kernel-v1",
  "title": "TRM ARC‑AGI‑2 Inference",
  "code_file": "trm_arc2_infer.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": "false",
  "enable_gpu": "true",
  "enable_internet": "false",
  "dataset_sources": [
    "<your-username>/trm-arc2-code-v1",
    "<your-username>/trm-arc2-weights-v1"
  ],
  "competition_sources": ["arc-prize-2025"],
  "kernel_sources": [],
  "model_sources": []
}
```
- Reference for fields & allowed values comes from Kaggle API docs. If an API injects a "c/" prefix into competitions, drop it—use the slug only ("arc-prize-2025").  [GitHub]

D4. Push notebook via API and run
```bash
kaggle kernels init -p kaggle_kernel_trm/
# overwrite kernel-metadata.json with the above
kaggle kernels push -p kaggle_kernel_trm/
# later updates
kaggle kernels push -p kaggle_kernel_trm/ -m "tuned beam width; faster postprocessing"

# status and outputs
kaggle kernels status <your-username>/trm-arc2-kernel-v1
kaggle kernels output <your-username>/trm-arc2-kernel-v1 -p out/
```
- Ensure GPU use; choose batch sizes to finish < 12h and within memory.  [ARC Prize]

Phase E — Validate output format, then Submit
E1. Local validation (optional redundancy)
- File name must be submission.json (exact).
- Every task_id from test challenges present; each test entry has exactly two keys (attempt_1, attempt_2) in the exact order of test inputs.  [ARC Prize]

E2. Submit from the notebook Output
- After the run completes, open the kernel Output tab and click Submit to Competition (canonical path for code competitions). If Kaggle later exposes a supported API submit, wire it in; until then, keep UI for final submit.  [Kaggle]

4) Inference specifics: adapting TRM to ARC Prize 2025
Data format
- ARC tasks are JSON with train and test grids of integers. Load competition inputs from /kaggle/input/arc-prize-2025/… and preserve the order of test inputs.  [ARC Prize]

Two attempts (required)
- attempt_1: deterministic greedy/fixed‑beam decode; fast and stable.
- attempt_2: diversified search (beam with random tie‑breaks; palette/geometry invariances), bounded by per‑task time.  [ARC Prize]

Budgets & resources
- GPU target: L4x4 (~96 GB). Use gradient‑off inference, AMP where safe, and chunked evaluation to avoid OOM. Respect the ≤ 12h global cap with global/per‑task timers.  [ARC Prize]

Weights
- Load from the public Kaggle weights dataset path, e.g. /kaggle/input/trm-arc2-weights-v1/weights/arc2_trm_7m_v1.safetensors.

Schema guard (prevent 0‑score)
- Validate submission.json for: correct name; full coverage of task_ids; exactly two attempts per test output; preserved order. Use the sample_submission.json from the Data tab as a structural reference.  [ARC Prize]

5) Robustness and risk controls
- Time slicing: compute total outputs; reserve ~10% headroom; enforce per‑output budget and global watchdog (e.g., kill at 11.5h but write current best output).  [ARC Prize]
- Memory: automatic mixed precision; dynamic batch fallback (halve on OOM and retry); prefer smaller model variants if needed.  [ARC Prize]
- Offline dependencies: prefer vendoring; if needed, pip install from local wheel path only (no internet).  [ARC Prize]
- Licensing: TRM is MIT‑licensed; ensure vendored code and shipped wheels are license‑compatible; declare licenses in dataset READMEs/metadata.  [GitHub]
- Competition slug: Use competition_sources: ["arc-prize-2025"] (no "c/" prefix).  [GitHub]

6) Hardened templates and code skeletons
A) dataset-metadata.json (weights)
```json
{
  "title": "TRM Weights (ARC‑AGI‑2) v1",
  "id": "<your-username>/trm-arc2-weights-v1",
  "licenses": [{"name": "MIT"}],
  "resources": [
    {"path": "weights/arc2_trm_7m_v1.safetensors", "description": "Checkpoint"}
  ]
}
```

B) dataset-metadata.json (code)
```json
{
  "title": "TRM Inference (ARC‑AGI‑2) code v1",
  "id": "<your-username>/trm-arc2-code-v1",
  "licenses": [{"name": "MIT"}],
  "resources": [
    {"path": "trm/__init__.py"},
    {"path": "infer_arc.py"},
    {"path": "wheels/adam_atan2_pytorch-*.whl", "description": "offline wheel (optional)"}
  ]
}
```

C) kernel-metadata.json (see Phase D3)
- Fields and allowed values come from Kaggle API docs.  [GitHub]

D) trm_arc2_infer.py (shim)
```python
import sys, pathlib
CODE_ROOT = pathlib.Path("/kaggle/input/<your-username>/trm-arc2-code-v1")
sys.path.insert(0, str(CODE_ROOT))
from infer_arc import main as run_infer

if __name__ == "__main__":
    run_infer()  # must write /kaggle/working/submission.json
```

E) infer_arc.py (behavior contract)
- Locate test challenges under /kaggle/input/arc-prize-2025 using a robust glob (e.g., *test*challenge*.json); raise if missing.  [Kaggle]
- Load TRM from weights dataset; for each test input, produce exactly two attempts and append in input order.
- Validate schema; write /kaggle/working/submission.json.  [ARC Prize]

Pseudocode (minimal)
```python
# Pseudocode – pure-Python, deterministic default, no internet
import json, time
from pathlib import Path
import torch
from trm.model import TinyRecursiveModel
from trm.utils import load_checkpoint, arc_io

COMP_ROOT = Path("/kaggle/input/arc-prize-2025")
WEIGHTS = Path("/kaggle/input/trm-arc2-weights-v1/weights/arc2_trm_7m_v1.safetensors")
OUT = Path("/kaggle/working/submission.json")

def load_test_challenges():
    test_json = next((p for p in COMP_ROOT.glob("*test*challenges*.json")), None)
    if test_json is None:
        raise FileNotFoundError("Could not locate ARC test challenges JSON in competition input.")
    return json.loads(test_json.read_text())

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TinyRecursiveModel(...)
    load_checkpoint(model, WEIGHTS)
    model.to(device).eval()

    challenges = load_test_challenges()
    solutions = {}
    t0 = time.time()

    for task_id, task in arc_io.iter_tasks(challenges):
        preds = []
        for test_input in task["test"]:
            a1 = trm_decode(model, test_input, mode="greedy")
            a2 = trm_decode(model, test_input, mode="diversified")
            preds.append({"attempt_1": a1, "attempt_2": a2})
        solutions[task_id] = preds
        if time.time() - t0 > 11.5 * 3600:
            break

    OUT.write_text(json.dumps(solutions, indent=2))

if __name__ == "__main__":
    main()
```

7) Monitoring and iteration loop
- Runs & outputs: use kaggle kernels status … and kaggle kernels output … to fetch logs and artifacts for local inspection.  [Medium]
- Leaderboard: ARC Prize uses semi‑private evaluation for public ranking and a private set for final ranking; avoid overfitting to public score.  [ARC Prize]
- Daily caps: follow Kaggle daily submission limits (typically 3–5/day; check the competition Rules/Discussions).  [Kaggle]
- Iteration knobs (TRM): recursion schedules (H_cycles, L_cycles), decode width, and per‑puzzle priors; diversify the second attempt while staying within the budget.  [GitHub]

8) TL;DR commands (copy/paste)
Datasets
```bash
kaggle datasets init -p kaggle_trm_weights/
kaggle datasets create -p kaggle_trm_weights/ --public

kaggle datasets init -p kaggle_trm_code/
kaggle datasets create -p kaggle_trm_code/ --public
```
Kernel
```bash
kaggle kernels init -p kaggle_kernel_trm/
# overwrite kernel-metadata.json per Phase D3
kaggle kernels push -p kaggle_kernel_trm/
kaggle kernels status  <you>/trm-arc2-kernel-v1
kaggle kernels output  <you>/trm-arc2-kernel-v1 -p out/
```
Submit
- After run completes → Kernel Output → Submit to Competition (code‑submission flow).  [Kaggle]

9) Risks (with mitigations)
- Malformed submission.json → 0 score → Strict schema guard and diff against sample_submission.json.  [Kaggle]
- Run > 12h → 0 score → Per‑output + global timers; cheap attempt_1; watchdog exits gracefully while still writing a complete submission.  [ARC Prize]
- OOM on L4x4 → Crash → AMP + dynamic batch fallback; reduce batch sizes or model variants.  [ARC Prize]
- Offline deps break → Crash → Vendor pure‑Python; prebuild wheels; import‑then‑install‑local fallback.
- Incorrect competition slug → Kernel doesn’t attach → Use competition_sources:["arc-prize-2025"].  [GitHub]
- UI‑only final submit → Manual step → Assume one click on Submit to Competition after a passing run; wire programmatic submit only if Kaggle exposes it later.  [Kaggle]

10) References (anchors)
- ARC Prize 2025 Official Guide — code‑submission requirements (Notebook, no internet, ≤12h), L4x4 hardware with ~96 GB, submission.json name, two attempts, format example, evaluation description.  [ARC Prize]
- Kaggle API Wiki — kernel metadata fields (including competition_sources / dataset_sources), dataset metadata examples; CLI flow for init|create|push|status|output.  [GitHub]
- Kaggle ARC Prize 2025 Data page — sample_submission.json and test‑file swapping notes (placeholders vs evaluation files).  [Kaggle]
- TRM repo README (SamsungSAILMontreal/TinyRecursiveModels) — dataset builders, training commands, TRM architecture knobs.  [GitHub]
- TRM paper (Oct 6, 2025) — ~45% ARC‑AGI‑1 and ~8% ARC‑AGI‑2, conceptual description.  [ar5iv]
- Additional references: Medium (Kaggle dataset/versioning examples), datawookie.dev (Kaggle CLI/credentials), PyPI (package notes).

Appendix — Why this should work
- Rules fit (Notebook‑only, no internet, ≤12h, L4x4, submission.json, two attempts) come directly from the ARC Prize Guide and Kaggle’s evaluation docs.  [ARC Prize]
- Format fit: Example JSON and ordering guarantees are documented; Kaggle’s Data tab provides a sample to validate structure.  [ARC Prize]
- API fit: Dataset/kernel metadata fields, CLI init|create|version|push|status|output, are documented on Kaggle’s API wiki.  [GitHub]
- TRM fit: Small (~7M) model with reported scores; we ship only inference code + weights in offline datasets.  [arXiv
]