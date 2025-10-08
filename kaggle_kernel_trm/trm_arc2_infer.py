import json
import os
import sys
import time
from collections import Counter


def _fallback_main():
    # Minimal inline fallback to ensure a valid submission even if dataset import fails
    paths = [
        "/kaggle/input/arc-prize-2025/arc-agi_test-challenges.json",
        "/kaggle/input/arc-prize-2025/arc-agi_test_challenges.json",
    ]
    test_path = None
    for p in paths:
        if os.path.exists(p):
            test_path = p
            break
    if test_path is None:
        raise FileNotFoundError("ARC test JSON not found in expected locations")

    with open(test_path, "r") as f:
        data = json.load(f)

    def iter_tasks(d):
        if isinstance(d, dict):
            return list(d.items())
        elif isinstance(d, list):
            out = []
            for it in d:
                tid = it.get("id") or it.get("task_id")
                out.append((str(tid), it))
            return out
        raise TypeError("Unexpected JSON format for tasks")

    def ensure_int_grid(g):
        return [[int(v) for v in row] for row in g]

    def mode_val(g):
        c = Counter()
        for r in g:
            c.update(r)
        items = [(k, v) for k, v in c.items() if 0 <= k <= 9]
        if not items:
            return 0
        items.sort(key=lambda x: (-x[1], x[0]))
        return items[0][0]

    def attempts(inp):
        inp = ensure_int_grid(inp)
        h, w = len(inp), (len(inp[0]) if inp else 0)
        a1 = [row[:] for row in inp]
        mv = mode_val(inp)
        a2 = [[mv for _ in range(w)] for _ in range(h)]
        return a1, a2

    subm = {}
    for tid, task in iter_tasks(data):
        preds = []
        for t in task.get("test", []):
            a1, a2 = attempts(t.get("input"))
            preds.append({"attempt_1": a1, "attempt_2": a2})
        subm[str(tid)] = preds

    os.makedirs("/kaggle/working", exist_ok=True)
    with open("/kaggle/working/submission.json", "w") as f:
        json.dump(subm, f)


def main():
    # Try TRM inference first (v2 code dataset), then baseline (v1), then inline fallback
    tried = []
    # TRM code dataset v2
    try:
        sys.path.append('/kaggle/input/seconds0/trm-arc2-code-v2')
        import infer_trm_arc  # type: ignore
        return infer_trm_arc.main()
    except Exception as e:
        tried.append(f"trm-arc2-code-v2: {e}")
        # Drop path in case of partial imports
        if '/kaggle/input/seconds0/trm-arc2-code-v2' in sys.path:
            sys.path.remove('/kaggle/input/seconds0/trm-arc2-code-v2')

    # Baseline code dataset v1
    try:
        sys.path.append('/kaggle/input/seconds0/trm-arc2-code-v1')
        import infer_arc  # type: ignore
        return infer_arc.main()
    except Exception as e:
        tried.append(f"trm-arc2-code-v1: {e}")
        if '/kaggle/input/seconds0/trm-arc2-code-v1' in sys.path:
            sys.path.remove('/kaggle/input/seconds0/trm-arc2-code-v1')

    # Inline fallback to ensure valid submission
    _fallback_main()


if __name__ == "__main__":
    main()
    # v3: inline fallback if dataset import fails
