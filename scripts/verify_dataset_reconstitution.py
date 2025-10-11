#!/usr/bin/env python3
"""
Verify that an ARC-AGI dataset built by trm_repo/dataset/build_arc_dataset.py
was reconstituted correctly.

Checks (fast, read-only):
- Required files exist (train/test dataset.json, identifiers.json, test_puzzles.json)
- Basic metadata invariants (seq_len=900, vocab_size=12, PAD/EOS ranges)
- Index invariants (len(puzzle_indices)=len(puzzle_identifiers)+1; groups monotonic)
- Test coverage: for a random sample of test examples, the label grid (after
  de-augmenting via inverse_aug using identifiers.json) matches one of the
  official evaluation2 test labels for that puzzle.

Usage:
  python3 scripts/verify_dataset_reconstitution.py --dataset data/arc2concept-aug-1000

Optional:
  --sample 50  (how many test examples to verify)
  --combined trm_repo/kaggle/combined  (where to load official evaluation2 JSONs)
"""
import argparse
import json
import os
import random
from typing import Any, Dict, List, Tuple

import numpy as np


def _load_json(path: str):
    with open(path, "r") as f:
        return json.load(f)


def _flat_to_grid(flat: np.ndarray, max_size: int = 30) -> np.ndarray:
    assert flat.ndim == 1 and flat.size == max_size * max_size
    return flat.reshape(max_size, max_size)


def _crop_seq_to_grid(flat: np.ndarray) -> np.ndarray:
    """Inverse of translational framing: find largest rectangle without EOS (1) and map 2..11 -> 0..9."""
    grid = _flat_to_grid(flat)
    nr, nc = grid.shape
    max_area = 0
    max_r = max_c = 0
    for r in range(1, nr + 1):
        num_c = nc
        for c in range(1, num_c + 1):
            x = grid[r - 1, c - 1]
            if (x < 2) or (x > 11):
                num_c = c - 1
                break
        area = r * num_c
        if area > max_area:
            max_area = area
            max_r, max_c = r, num_c
    out = grid[:max_r, :max_c] - 2
    return out.astype(np.uint8)


def _grid_hash(grid: np.ndarray) -> str:
    import hashlib
    assert grid.ndim == 2 and grid.dtype == np.uint8
    buf = [x.to_bytes(1, "big") for x in grid.shape]
    buf.append(grid.tobytes())
    return hashlib.sha256(b"".join(buf)).hexdigest()


def _inverse_aug_from_name(name: str):
    # Matches dataset.build_arc_dataset.inverse_aug
    if "|||" not in name:
        return name, (lambda x: x)
    trans_id, perm = name.split("|||")[-2:]
    trans_id = int(trans_id[1:])
    # inverse of color perm recorded as string of digits '012345678'
    inv_perm = np.argsort(list(perm)).astype(np.uint8)

    # inverse of dihedral transform
    def inverse_dihedral_transform(grid: np.ndarray, trans_id: int) -> np.ndarray:
        # trans_id in [0..7], reverse of dataset.common.dihedral_transform
        g = grid
        # implement minimal inverse using rotations/flips shorthand
        # 0: identity; 1: rot90; 2: rot180; 3: rot270; 4: flip; 5: flip+rot90; 6: flip+rot180; 7: flip+rot270
        # Inverse is the transpose of the forward mapping.
        if trans_id == 0:
            return g
        elif trans_id == 1:
            return np.rot90(g, k=3)
        elif trans_id == 2:
            return np.rot90(g, k=2)
        elif trans_id == 3:
            return np.rot90(g, k=1)
        elif trans_id == 4:
            return np.fliplr(g)
        elif trans_id == 5:
            return np.rot90(np.fliplr(g), k=3)
        elif trans_id == 6:
            return np.rot90(np.fliplr(g), k=2)
        elif trans_id == 7:
            return np.rot90(np.fliplr(g), k=1)
        return g

    def inv_map(grid: np.ndarray) -> np.ndarray:
        return inv_perm[inverse_dihedral_transform(grid, trans_id)]

    return name.split("|||")[0], inv_map


def _load_dataset_arrays(ds_dir: str, split: str) -> Dict[str, np.ndarray]:
    base = os.path.join(ds_dir, split)
    arrays = {}
    for field in ["inputs", "labels", "puzzle_identifiers", "puzzle_indices", "group_indices"]:
        path = os.path.join(base, f"all__{field}.npy")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing array: {path}")
        arrays[field] = np.load(path, mmap_mode="r")
    return arrays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="Path to built dataset dir (e.g., data/arc2concept-aug-1000)")
    ap.add_argument("--combined", default="trm_repo/kaggle/combined", help="Path to Kaggle combined JSONs (optional)")
    ap.add_argument("--sample", type=int, default=50, help="Number of test examples to verify")
    args = ap.parse_args()

    ds = args.dataset
    # Required files
    req = [
        os.path.join(ds, "train", "dataset.json"),
        os.path.join(ds, "test", "dataset.json"),
        os.path.join(ds, "identifiers.json"),
        os.path.join(ds, "test_puzzles.json"),
    ]
    for p in req:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing required dataset file: {p}")

    train_meta = _load_json(os.path.join(ds, "train", "dataset.json"))
    test_meta = _load_json(os.path.join(ds, "test", "dataset.json"))
    ids = _load_json(os.path.join(ds, "identifiers.json"))
    test_puzzles = _load_json(os.path.join(ds, "test_puzzles.json"))

    print("=== Metadata ===")
    print("Train:", train_meta)
    print("Test:", test_meta)
    assert train_meta["seq_len"] == 900 == test_meta["seq_len"], "seq_len must be 900"
    assert train_meta["vocab_size"] == 12 == test_meta["vocab_size"], "vocab_size must be 12 (PAD/EOS + 0..9)"
    assert train_meta["pad_id"] == 0 and test_meta["pad_id"] == 0
    assert train_meta["ignore_label_id"] == 0 and test_meta["ignore_label_id"] == 0

    # Arrays and invariants
    test_arrays = _load_dataset_arrays(ds, "test")
    n_puzzles = test_arrays["puzzle_identifiers"].size
    assert test_arrays["puzzle_indices"].size == n_puzzles + 1, "puzzle_indices must have +1 sentinel"
    assert test_arrays["group_indices"].size > 0
    assert test_arrays["inputs"].shape[0] == test_arrays["labels"].shape[0]
    print(f"Test puzzles: {n_puzzles} | examples: {test_arrays['inputs'].shape[0]}")

    # Label hashes from dataset's own test_puzzles.json (ground truth per dataset)
    ds_label_hashes: Dict[str, List[str]] = {}
    for name, task in test_puzzles.items():
        hs = []
        for pair in task.get("test", []):
            arr = np.array(pair["output"], dtype=np.uint8)
            hs.append(_grid_hash(arr))
        ds_label_hashes[name] = hs

    # Optionally also load official evaluation2 solutions for cross-checks when dataset is evaluation2
    eval_label_hashes: Dict[str, List[str]] = {}
    chal_path = os.path.join(args.combined, "arc-agi_evaluation2_challenges.json")
    sol_path = os.path.join(args.combined, "arc-agi_evaluation2_solutions.json")
    if os.path.exists(chal_path) and os.path.exists(sol_path):
        eval2_chal = _load_json(chal_path)
        eval2_sol = _load_json(sol_path)
        for name, task in eval2_chal.items():
            sols = eval2_sol.get(name)
            if sols is None:
                continue
            hs = []
            for sol in sols:
                arr = np.array(sol, dtype=np.uint8)
                hs.append(_grid_hash(arr))
            eval_label_hashes[name] = hs

    # Sample verification of test examples: de-augment labels and compare hashes to official labels
    total = min(args.sample, int(test_arrays["inputs"].shape[0]))
    ok = 0
    ok_eval = 0
    for _ in range(total):
        # pick a random example index; map it to its puzzle id
        idx = random.randrange(test_arrays["inputs"].shape[0])
        # find puzzle index via binary search on puzzle_indices
        pidx = int(np.searchsorted(test_arrays["puzzle_indices"], idx, side="right") - 1)
        pid = int(test_arrays["puzzle_identifiers"][pidx])
        name = ids[pid]
        orig_name, inv_map = _inverse_aug_from_name(name)
        lbl_flat = test_arrays["labels"][idx]
        lbl_grid = _crop_seq_to_grid(lbl_flat)
        lbl_orig = inv_map(lbl_grid)
        h = _grid_hash(lbl_orig)
        # Compare against dataset's test_puzzles.json
        if h in ds_label_hashes.get(orig_name, []):
            ok += 1
        # If official eval available, compare too (may not match for non-eval datasets)
        if eval_label_hashes and h in eval_label_hashes.get(orig_name, []):
            ok_eval += 1
    ratio = ok / max(total, 1)
    print(f"Label match vs dataset test_puzzles.json: {ok}/{total} ({ratio:.1%})")
    if eval_label_hashes:
        ratio2 = ok_eval / max(total, 1)
        print(f"Label match vs official evaluation2 solutions: {ok_eval}/{total} ({ratio2:.1%})")
    if ratio < 0.9:
        print("WARNING: Low label match vs dataset test_puzzles.json — investigate dataset build or inverse_aug consistency.")

    print("Done.")


if __name__ == "__main__":
    main()
