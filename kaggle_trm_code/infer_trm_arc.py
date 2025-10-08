import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple, Optional


KAGGLE_TEST_JSONS = [
    "/kaggle/input/arc-prize-2025/arc-agi_test-challenges.json",
    "/kaggle/input/arc-prize-2025/arc-agi_test_challenges.json",
]


def _read_json(path: str) -> Any:
    with open(path, "r") as f:
        return json.load(f)


def _find_test_json() -> str:
    for p in KAGGLE_TEST_JSONS:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"ARC Prize 2025 test JSON not found. Checked: {KAGGLE_TEST_JSONS}"
    )


def _ensure_int_grid(grid: Any) -> List[List[int]]:
    return [[int(v) for v in row] for row in grid]


def _grid_shape(grid: List[List[int]]) -> Tuple[int, int]:
    return (len(grid), len(grid[0]) if grid else 0)


def _pad_and_frame(grid: List[List[int]], max_size: int = 30) -> List[int]:
    # Convert HxW grid of 0..9 to a 30x30 flattened sequence with EOS framing.
    # Tokens: 0=PAD, 1=EOS, 2..11 = colors 0..9.
    grid = _ensure_int_grid(grid)
    h, w = _grid_shape(grid)
    assert h <= max_size and w <= max_size
    arr = [[0] * max_size for _ in range(max_size)]
    # place at (0,0)
    for r in range(h):
        for c in range(w):
            arr[r][c] = grid[r][c] + 2
    # EOS frame
    if h < max_size:
        for c in range(w):
            arr[h][c] = 1
    if w < max_size:
        for r in range(h):
            arr[r][w] = 1
    # flatten
    flat: List[int] = []
    for r in range(max_size):
        flat.extend(arr[r])
    return flat


def _crop_and_unpad(flat: List[int], max_size: int = 30) -> List[List[int]]:
    # Inverse of _pad_and_frame: find rectangle without EOS (1) and map 2..11 -> 0..9
    # Input: flat sequence len 900.
    assert len(flat) == max_size * max_size
    grid = [flat[i * max_size : (i + 1) * max_size] for i in range(max_size)]
    nr, nc = max_size, max_size
    max_area = 0
    max_r = max_c = 0
    for r in range(1, nr + 1):
        num_c = nc
        for c in range(1, num_c + 1):
            x = grid[r - 1][c - 1]
            if (x < 2) or (x > 11):
                num_c = c - 1
                break
        area = r * num_c
        if area > max_area:
            max_area = area
            max_r, max_c = r, num_c
    out = []
    for r in range(max_r):
        out.append([grid[r][c] - 2 for c in range(max_c)])
    return out


def _baseline_attempts(inp: List[List[int]]) -> Tuple[List[List[int]], List[List[int]]]:
    # Fallback: identity + fill with 0
    inp = _ensure_int_grid(inp)
    h, w = _grid_shape(inp)
    a1 = [row[:] for row in inp]
    a2 = [[0 for _ in range(w)] for _ in range(h)]
    return a1, a2


def _load_trm(weights_dir: str, device: str = "cuda"):
    # Lazy import torch and TRM pieces only when weights are present.
    import torch

    # Try to import vendor TRM if present on path.
    sys.path.append(os.path.dirname(__file__))
    try:
        # Expect a vendor copy under kaggle_trm_code/trm_vendor/models/...
        sys.path.append(os.path.join(os.path.dirname(__file__), "trm_vendor"))
        from models.recursive_reasoning.trm import TinyRecursiveReasoningModel_ACTV1  # type: ignore
    except Exception as e:
        raise ImportError(
            f"TRM vendor code not found. Expected 'trm_vendor/models/...'. Error: {e}"
        )

    # Load config
    cfg_path = os.path.join(weights_dir, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, "r") as f:
            cfg = json.load(f)
    else:
        # Minimal default compatible with ARC tokens and 30x30 seq
        cfg = dict(
            batch_size=1,
            seq_len=30 * 30,
            puzzle_emb_ndim=0,
            num_puzzle_identifiers=1,
            vocab_size=12,
            H_cycles=3,
            L_cycles=6,
            H_layers=0,
            L_layers=2,
            hidden_size=512,
            expansion=4,
            num_heads=8,
            pos_encodings="rope",
            rms_norm_eps=1e-5,
            rope_theta=10000.0,
            halt_max_steps=16,
            halt_exploration_prob=0.0,
            forward_dtype="bfloat16",
            mlp_t=False,
            puzzle_emb_len=16,
            no_ACT_continue=True,
        )

    # Instantiate model
    model = TinyRecursiveReasoningModel_ACTV1(cfg)
    if device == "cuda":
        model = model.cuda()
    model = model.eval()

    # Load weights (.pt or .safetensors via torch.load)
    ckpt = None
    for fn in [
        "model.pt",
        "model.safetensors",
    ]:
        p = os.path.join(weights_dir, fn)
        if os.path.exists(p):
            ckpt = p
            break
    if ckpt is None:
        # Try any file in dir
        for fn in sorted(os.listdir(weights_dir)):
            if fn.endswith((".pt", ".bin", ".safetensors")):
                ckpt = os.path.join(weights_dir, fn)
                break
    if ckpt is None:
        raise FileNotFoundError(f"No checkpoint file found in {weights_dir}")

    state = torch.load(ckpt, map_location=device)
    # Load non-strict to accommodate puzzle_emb differences
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        # Not fatal in inference, but keep a trace
        print({"missing_keys": missing, "unexpected_keys": unexpected})

    return model


def _infer_trm_single(model, grid_in: List[List[int]], device: str = "cuda") -> List[List[int]]:
    import torch
    # Build batch
    flat = _pad_and_frame(grid_in)
    inputs = torch.tensor([flat], dtype=torch.int32, device=device)
    labels = torch.full_like(inputs, fill_value=-100)  # ignore
    puzzle_ids = torch.zeros((1,), dtype=torch.int32, device=device)
    batch = {"inputs": inputs, "labels": labels, "puzzle_identifiers": puzzle_ids}

    # Run ACT loop until halting or max steps
    carry = model.initial_carry(batch)
    all_finish = False
    last_pred: Optional[List[int]] = None
    steps = 0
    while not all_finish and steps < 64:
        carry, outputs = model(carry=carry, batch=batch)
        preds = outputs["logits"].argmax(dim=-1)[0].tolist()
        last_pred = preds
        steps += 1
        # force continue for a few steps; rely on `halt_max_steps` inside the model otherwise
        all_finish = bool(carry.halted.all().item())
    if last_pred is None:
        # Fallback to identity
        return [row[:] for row in grid_in]
    return _crop_and_unpad(last_pred)


def generate_submission_with_trm(weights_dir: str, test_json_path: str, device: str = "cuda") -> Dict[str, List[Dict[str, List[List[int]]]]]:
    data = _read_json(test_json_path)
    model = _load_trm(weights_dir, device=device)
    submission: Dict[str, List[Dict[str, List[List[int]]]]] = {}

    def _iter_items(d: Any):
        if isinstance(d, dict):
            return list(d.items())
        elif isinstance(d, list):
            out = []
            for it in d:
                out.append((str(it.get("id") or it.get("task_id")), it))
            return out
        else:
            raise TypeError("Unexpected test JSON structure")

    for tid, task in _iter_items(data):
        preds: List[Dict[str, List[List[int]]]] = []
        for t in task.get("test", []):
            inp = t.get("input")
            if inp is None:
                raise ValueError(f"Missing 'input' for test case in task {tid}")
            out_grid = _infer_trm_single(model, inp, device=device)
            # Two identical attempts are allowed by the rules
            preds.append({"attempt_1": out_grid, "attempt_2": out_grid})
        submission[tid] = preds
    return submission


def save_submission(path: str, subm: Dict[str, Any]) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w") as f:
        json.dump(subm, f)


def main(argv: Optional[List[str]] = None) -> None:
    t0 = time.time()
    log_lines: List[str] = []
    try:
        # Optional CLI overrides: [test_json_path] [weights_dir] [submission_path]
        arg_test = argv[0] if argv and len(argv) >= 1 and os.path.exists(argv[0]) else None
        arg_weights = argv[1] if argv and len(argv) >= 2 and os.path.isdir(argv[1]) else None
        arg_submit = argv[2] if argv and len(argv) >= 3 else None

        # Determine device
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"

        test_json = arg_test or _find_test_json()
        log_lines.append(f"Using test JSON: {test_json}")

        weights_dir = arg_weights or os.environ.get("TRM_WEIGHTS_DIR", "/kaggle/input/seconds0/trm-arc2-weights-v1/weights")
        if os.path.isdir(weights_dir):
            subm = generate_submission_with_trm(weights_dir, test_json, device=device)
        else:
            log_lines.append("Weights dir not found; falling back to baseline attempts")
            data = _read_json(test_json)
            subm: Dict[str, List[Dict[str, List[List[int]]]]] = {}
            for tid, task in (data.items() if isinstance(data, dict) else [(str(x.get("id") or x.get("task_id")), x) for x in data]):
                preds = []
                for t in task.get("test", []):
                    a1, a2 = _baseline_attempts(t.get("input"))
                    preds.append({"attempt_1": a1, "attempt_2": a2})
                subm[str(tid)] = preds

        # Output path: env or CLI or Kaggle default
        out_path = arg_submit or os.environ.get("SUBMISSION_PATH", "/kaggle/working/submission.json")
        out_dir = os.path.dirname(out_path)
        if out_dir and not os.path.isdir(out_dir):
            os.makedirs(out_dir, exist_ok=True)
        save_submission(out_path, subm)
        dt = time.time() - t0
        log_lines.append(f"Wrote submission to {out_path}")
        log_lines.append(f"Elapsed: {dt:.2f}s | Tasks: {len(subm)}")
    except Exception as e:
        log_lines.append(f"ERROR: {e}")
        raise
    finally:
        try:
            with open("/kaggle/working/log.txt", "w") as lf:
                lf.write("\n".join(log_lines) + "\n")
        except Exception:
            pass


if __name__ == "__main__":
    main(sys.argv[1:])
