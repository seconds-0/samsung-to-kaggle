#!/usr/bin/env python3
"""
Compute ARC pass@K from a saved evaluator submission.json and the official
evaluation2 solutions, for quick offline verification inside a pod or locally.

Usage:
  python3 scripts/offline_passk_check.py \
    --submission checkpoints/<run>/evaluator_ARC_step_<N>/submission.json \
    --solutions trm_repo/kaggle/combined/arc-agi_evaluation2_solutions.json \
    --challenges trm_repo/kaggle/combined/arc-agi_evaluation2_challenges.json

Outputs pass@{1,2,5,10,100,1000} over puzzles present in all three files.
"""
import argparse
import json
from collections import defaultdict
from typing import Any, Dict, List


def _ensure_int_grid(grid: Any) -> List[List[int]]:
    return [[int(v) for v in row] for row in grid]


def compute_passk(submission: Dict[str, Any], solutions: Dict[str, Any], challenges: Dict[str, Any]):
    Ks = [1, 2, 5, 10, 100, 1000]
    correct = {k: 0.0 for k in Ks}

    sub_keys = set(submission.keys())
    sol_keys = set(solutions.keys())
    chal_keys = set(challenges.keys())
    common = sorted(list(sub_keys & sol_keys & chal_keys))

    num_puzzles = 0
    for pid in common:
        preds = submission[pid]
        test_items = challenges[pid]["test"]
        sol_items = solutions[pid]
        if len(preds) != len(sol_items):
            continue  # skip inconsistent puzzle
        num_puzzles += 1

        perK = defaultdict(int)
        for i, _ in enumerate(test_items):
            lbl = _ensure_int_grid(sol_items[i])
            attempts = []
            for j in range(1, 3):
                att = preds[i].get(f"attempt_{j}")
                if att is not None:
                    attempts.append(_ensure_int_grid(att))
            for K in Ks:
                ok = any((a == lbl) for a in attempts[: min(K, len(attempts))])
                perK[K] += int(ok)
        ntest = len(test_items)
        for K in Ks:
            correct[K] += perK[K] / max(ntest, 1)

    if num_puzzles == 0:
        return {f"ARC/pass@{K}": None for K in Ks}, 0
    return {f"ARC/pass@{K}": correct[K] / num_puzzles for K in Ks}, num_puzzles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", required=True)
    ap.add_argument("--solutions", required=True)
    ap.add_argument("--challenges", required=True)
    args = ap.parse_args()

    sub = json.load(open(args.submission, "r"))
    sols = json.load(open(args.solutions, "r"))
    chal = json.load(open(args.challenges, "r"))
    metrics, n = compute_passk(sub, sols, chal)
    print(f"Puzzles evaluated: {n}")
    for k in sorted(metrics):
        v = metrics[k]
        print(f"{k}: {v:.6f}" if v is not None else f"{k}: N/A")


if __name__ == "__main__":
    main()

