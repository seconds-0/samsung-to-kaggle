import json
import os
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Tuple, Union


KAGGLE_TEST_JSONS = [
    "/kaggle/input/arc-prize-2025/arc-agi_test-challenges.json",
    # Fallbacks if Kaggle updates the paths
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


def _mode_value(grid: List[List[int]]) -> int:
    cnt = Counter()
    for row in grid:
        cnt.update(row)
    # Restrict to ARC colors 0..9
    items = [(c, n) for c, n in cnt.items() if 0 <= c <= 9]
    if not items:
        return 0
    items.sort(key=lambda x: (-x[1], x[0]))
    return items[0][0]


def _attempts_for_input_grid(inp: List[List[int]]) -> Tuple[List[List[int]], List[List[int]]]:
    inp = _ensure_int_grid(inp)
    h, w = _grid_shape(inp)
    # attempt_1: identity baseline
    attempt_1 = [row[:] for row in inp]
    # attempt_2: filled with modal value
    mv = _mode_value(inp)
    attempt_2 = [[mv for _ in range(w)] for _ in range(h)]
    return attempt_1, attempt_2


def _iter_tasks(data: Any) -> List[Tuple[str, Dict[str, Any]]]:
    # Accept dict[str, task] or list[task] where task has an "id"/"task_id"
    if isinstance(data, dict):
        # Rely on JSON insertion order preservation in Python 3.7+
        return list(data.items())
    elif isinstance(data, list):
        out: List[Tuple[str, Dict[str, Any]]] = []
        for item in data:
            if isinstance(item, dict):
                tid = item.get("id") or item.get("task_id")
                if tid is None:
                    raise ValueError("Task list item missing id/task_id")
                out.append((str(tid), item))
        return out
    else:
        raise TypeError("Unrecognized test JSON format: expected dict or list")


def generate_submission(test_json_path: str) -> Dict[str, List[Dict[str, List[List[int]]]]]:
    data = _read_json(test_json_path)
    submission: Dict[str, List[Dict[str, List[List[int]]]]] = {}

    for task_id, task in _iter_tasks(data):
        tests = task.get("test") or []
        task_preds: List[Dict[str, List[List[int]]]] = []
        for t in tests:
            inp = t.get("input")
            if inp is None:
                raise ValueError(f"Missing 'input' for test case in task {task_id}")
            a1, a2 = _attempts_for_input_grid(inp)
            task_preds.append({"attempt_1": a1, "attempt_2": a2})
        submission[str(task_id)] = task_preds
    return submission


def save_submission(path: str, subm: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(subm, f)


def main(argv: Union[List[str], None] = None) -> None:
    t0 = time.time()
    log_lines: List[str] = []
    try:
        test_json = _find_test_json()
        log_lines.append(f"Found test JSON: {test_json}")
        subm = generate_submission(test_json)
        out_path = "/kaggle/working/submission.json"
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

