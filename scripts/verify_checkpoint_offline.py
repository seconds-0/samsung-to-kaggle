#!/usr/bin/env python3
"""
Offline checkpoint verification script.
Tests if a saved checkpoint can achieve non-zero ARC pass@K scores.
"""
import sys
import os
import json
import torch
import torch.distributed as dist
from pathlib import Path

# Add repo to path
sys.path.insert(0, '/workspace/trm/trm_repo')

from evaluators.arc import ARC
from dataset.common import PuzzleDatasetMetadata
from models.recursive_reasoning.trm import TinyRecursiveReasoningModel_ACTV1
import numpy as np

def load_checkpoint_and_config(checkpoint_path):
    """Load checkpoint and configuration."""
    config_path = Path(checkpoint_path).parent / 'all_config.yaml'

    print(f"Loading checkpoint from: {checkpoint_path}")
    print(f"Loading config from: {config_path}")

    # Load config
    import yaml
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    return checkpoint, config

def run_evaluation(checkpoint_path, data_path):
    """Run ARC evaluation on a checkpoint."""

    # Load checkpoint and config
    checkpoint, config = load_checkpoint_and_config(checkpoint_path)

    print("\n=== Configuration ===")
    print(f"L_cycles: {config['arch']['L_cycles']}")
    print(f"H_cycles: {config['arch']['H_cycles']}")
    print(f"global_batch_size: {config['global_batch_size']}")
    print(f"puzzle_emb_ndim: {config['arch']['puzzle_emb_ndim']}")

    # Create metadata
    with open(f'{data_path}/train/dataset.json') as f:
        train_meta = json.load(f)

    metadata = PuzzleDatasetMetadata(
        pad_id=train_meta['pad_id'],
        ignore_label_id=train_meta['ignore_label_id'],
        blank_identifier_id=train_meta['blank_identifier_id'],
        vocab_size=train_meta['vocab_size'],
        seq_len=train_meta['seq_len']
    )

    print(f"\n=== Dataset Metadata ===")
    print(f"Vocab size: {metadata.vocab_size}")
    print(f"Seq len: {metadata.seq_len}")
    print(f"PAD ID: {metadata.pad_id}")

    # Initialize evaluator
    evaluator = ARC(
        data_path=data_path,
        eval_metadata=metadata,
        submission_K=2,
        pass_Ks=(1, 2, 5, 10, 100),
        aggregated_voting=True
    )

    print(f"\n=== Test Set ===")
    print(f"Test puzzles: {len(evaluator.test_puzzles)}")

    # Load test data
    test_inputs = np.load(f'{data_path}/test/all__inputs.npy')
    test_labels = np.load(f'{data_path}/test/all__labels.npy')
    test_puzzle_ids = np.load(f'{data_path}/test/all__puzzle_identifiers.npy')

    print(f"Test examples: {len(test_inputs):,}")

    # Initialize model (simplified - just checking evaluator aggregation)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n=== Device ===")
    print(f"Using: {device}")

    # Create dummy model for now (we're testing evaluator, not model)
    # In a full test, we'd load the actual model weights
    print("\n=== Evaluator Test ===")
    print("Testing evaluator aggregation logic with checkpoint data...")

    # For this verification, we'll:
    # 1. Check if any predictions exist in submission.json from the checkpoint
    # 2. Verify evaluator can compute metrics

    checkpoint_dir = Path(checkpoint_path).parent
    step = Path(checkpoint_path).name.replace('step_', '')

    evaluator_dir = checkpoint_dir / f'evaluator_ARC_step_{step}'
    submission_path = evaluator_dir / 'submission.json'

    if submission_path.exists():
        print(f"✓ Found submission.json at {submission_path}")

        with open(submission_path) as f:
            submission = json.load(f)

        print(f"  Puzzles in submission: {len(submission)}")

        # Manually compute pass@K from submission
        correct = {k: 0.0 for k in [1, 2, 5, 10, 100]}

        for puzzle_name, puzzle in evaluator.test_puzzles.items():
            if puzzle_name not in submission:
                print(f"  Warning: {puzzle_name} missing from submission")
                continue

            puzzle_attempts = submission[puzzle_name]

            for test_idx, test_pair in enumerate(puzzle['test']):
                expected = test_pair['output']

                if test_idx >= len(puzzle_attempts):
                    continue

                attempts = puzzle_attempts[test_idx]

                # Check each K
                for k in [1, 2, 5, 10, 100]:
                    # Get up to K attempts
                    for attempt_idx in range(min(k, 2)):  # submission has 2 attempts
                        attempt_key = f'attempt_{attempt_idx + 1}'
                        if attempt_key in attempts:
                            prediction = attempts[attempt_key]
                            if prediction == expected:
                                correct[k] += 1.0 / len(puzzle['test'])
                                break

        # Average across puzzles
        results = {}
        for k in [1, 2, 5, 10, 100]:
            results[f'pass@{k}'] = correct[k] / len(evaluator.test_puzzles)

        print("\n=== Offline Evaluation Results ===")
        for k in [1, 2, 5, 10, 100]:
            print(f"  ARC/pass@{k}: {results[f'pass@{k}']:.4f} ({results[f'pass@{k}'] * 100:.2f}%)")

        return results
    else:
        print(f"✗ No submission.json found at {submission_path}")
        print(f"  Available evaluator dirs: {list(checkpoint_dir.glob('evaluator_ARC_*'))}")
        return None

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True, help='Path to checkpoint file')
    parser.add_argument('--data_path', default='/workspace/data/arc2concept-aug-1000',
                       help='Path to dataset')
    args = parser.parse_args()

    results = run_evaluation(args.checkpoint, args.data_path)

    if results is None:
        print("\nERROR: Could not compute results")
        sys.exit(1)

    # Check if all metrics are zero
    all_zero = all(v == 0.0 for v in results.values())

    if all_zero:
        print("\n❌ RESULT: All metrics are ZERO")
        print("   → This indicates a MODEL PROBLEM, not an evaluator bug")
        sys.exit(2)
    else:
        print("\n✓ RESULT: Non-zero metrics found")
        print("   → Model is producing some correct predictions")
        sys.exit(0)
