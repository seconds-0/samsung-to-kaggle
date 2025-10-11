# Postmortem: PyTorch API Fix Failure (2025-10-08)

## Summary

**Incident:** 16-GPU smoke test deployment failed due to incomplete PyTorch API compatibility fixes
**Duration:** ~16 minutes of runtime before crash
**Root Cause:** Regex pattern in inline Python patch script failed to match multiline `nn.Buffer()` calls
**Impact:** Both master and worker pods crashed, Phase 2 smoke test failed

---

## Timeline of Events

### Initial Discovery (Previous Sessions)
**Original TRM Code:** Used `nn.Buffer()` constructor syntax that doesn't exist in any PyTorch version:
```python
self.weights = nn.Buffer(
    trunc_normal_init_(torch.empty((num_embeddings, embedding_dim)), std=init_std),
    persistent=True
)
```

**Correct PyTorch API:** Must use `register_buffer()` method instead:
```python
self.register_buffer(
    'weights',
    trunc_normal_init_(torch.empty((num_embeddings, embedding_dim)), std=init_std),
    persistent=True
)
```

**Special Case:** `local_weights` with `requires_grad=True` needs `nn.Parameter()`, not buffer:
```python
# WRONG:
self.local_weights = nn.Buffer(torch.zeros(..., requires_grad=True), persistent=False)

# RIGHT:
self.local_weights = nn.Parameter(torch.zeros(...), requires_grad=True)
```

### First Deployment Attempt
**Error Location:** `models/sparse_embedding.py:18`
```
AttributeError: module 'torch.nn' has no attribute 'Buffer'
```

**Fix Applied:** Local edit to `sparse_embedding.py` only (3 occurrences fixed)

### Second Deployment Attempt
**Error Location:** `models/layers.py:92`
**Same Error:** `nn.Buffer()` found in different file

**Realization:** Bug exists in 11+ files across the TRM codebase

### Comprehensive Fix Attempt (This Session)

**Investigation Results:**
- Found `nn.Buffer` in 11 files via Grep
- Created inline Python script using regex to fix ALL occurrences
- Applied to both `trm-smoke-test-coreweave.yaml` and `trm-production-16gpu.yaml`

**Deployment:**
- Applied YAMLs to CoreWeave cluster
- Both master and worker pods started
- PyTorch API patch script ran on both pods

**Patch Execution Logs:**

Master pod:
```
=== Applying PyTorch API fixes to ALL files with nn.Buffer() ===
✅ Fixed models/layers.py
✅ Fixed models/recursive_reasoning/hrm.py
✅ Fixed models/recursive_reasoning/trm.py
✅ Fixed models/recursive_reasoning/trm_hier6.py
✅ Fixed models/recursive_reasoning/trm_singlez.py

✅ Total files fixed: 5
```

Worker pod:
```
=== Applying PyTorch API fixes to ALL files with nn.Buffer() ===
✅ Fixed models/layers.py
✅ Fixed models/sparse_embedding.py
✅ Fixed models/recursive_reasoning/hrm.py
✅ Fixed models/recursive_reasoning/trm.py
✅ Fixed models/recursive_reasoning/trm_hier6.py
✅ Fixed models/recursive_reasoning/trm_singlez.py

✅ Total files fixed: 6
```

**Critical Observation:** Worker reported fixing `sparse_embedding.py`, but the error still occurred in that exact file!

---

## Root Cause Analysis

### The Buggy Regex Pattern

Our patch script used this pattern:
```python
content = re.sub(
    r'self\.(\w+) = nn\.Buffer\((.*?), persistent=(True|False)\)',
    replace_buffer,
    content
)
```

### Why It Failed

**Problem:** The `(.*?)` pattern is:
1. **Non-greedy** (matches minimum characters)
2. **Single-line only** (`.` doesn't match newlines by default in Python regex)

**Actual TRM Code Structure:**
```python
self.weights = nn.Buffer(
    trunc_normal_init_(torch.empty((num_embeddings, embedding_dim)), std=init_std),
    persistent=True
)
```

**What the regex expected:**
```python
self.weights = nn.Buffer(...all on one line..., persistent=True)
```

**Result:** The regex matched ZERO occurrences of the multiline pattern, silently failed to replace, and reported "success" because the file content changed for OTHER patterns (like the special `local_weights` case).

### Evidence from Logs

**Worker error at line 18 of sparse_embedding.py:**
```python
File "/workspace/trm/models/sparse_embedding.py", line 18, in __init__
    self.weights = nn.Buffer(
                   ^^^^^^^^^
AttributeError: module 'torch.nn' has no attribute 'Buffer'
```

This is the EXACT multiline pattern our regex failed to match.

**Master crash:** SIGABRT (signal 6) after worker failure, likely due to NCCL timeout waiting for worker to join distributed training.

---

## What Actually Got Fixed

The patch DID successfully fix:

1. **Single-line patterns in other files** (e.g., `layers.py` lines 92-93):
```python
self.cos_cached = nn.Buffer(emb.cos(), persistent=False)
self.sin_cached = nn.Buffer(emb.sin(), persistent=False)
```

2. **The special case for trainable parameters** (sparse_embedding.py):
```python
# BEFORE:
self.local_weights = nn.Buffer(torch.zeros(batch_size, embedding_dim, requires_grad=True), persistent=False)

# AFTER (correctly):
self.local_weights = nn.Parameter(torch.zeros(batch_size, embedding_dim), requires_grad=True)
```

### What Did NOT Get Fixed

**Multiline `nn.Buffer()` calls** like:
```python
self.weights = nn.Buffer(
    trunc_normal_init_(torch.empty((num_embeddings, embedding_dim)), std=init_std),
    persistent=True
)
```

This pattern appears in:
- `models/sparse_embedding.py` (at least 1 occurrence)
- Possibly other files we haven't seen crash yet

---

## Correct Fix

### Option 1: Use `re.DOTALL` Flag
```python
content = re.sub(
    r'self\.(\w+) = nn\.Buffer\((.*?), persistent=(True|False)\)',
    replace_buffer,
    content,
    flags=re.DOTALL  # Makes '.' match newlines
)
```

### Option 2: Use `[\s\S]*?` Pattern (Matches Any Character Including Newlines)
```python
content = re.sub(
    r'self\.(\w+) = nn\.Buffer\(([\s\S]*?), persistent=(True|False)\)',
    replace_buffer,
    content
)
```

### Option 3: Use `re.MULTILINE | re.DOTALL`
```python
import re

content = re.sub(
    r'self\.(\w+)\s*=\s*nn\.Buffer\(\s*(.*?)\s*,\s*persistent\s*=\s*(True|False)\s*\)',
    replace_buffer,
    content,
    flags=re.MULTILINE | re.DOTALL
)
```

---

## Lessons Learned

### Technical Lessons

1. **Regex `.` is single-line by default** - Always consider multiline patterns in code
2. **Silent failures are dangerous** - Our script reported "success" even though critical patterns weren't matched
3. **Test inline patches locally first** - Should have validated against actual TRM files before deployment
4. **Read the actual source code** - We assumed all `nn.Buffer()` calls were single-line based on grep output

### Process Lessons

1. **Verify patch effectiveness** - Should have checked actual file content after patch, not just "files changed" count
2. **Test regex patterns** - Should have tested regex against actual multiline code samples
3. **Incremental validation** - Could have deployed a "dry run" patch that prints matches without replacing
4. **Master/worker inconsistency** - Master fixed 5 files, worker fixed 6 - this discrepancy should have been investigated

---

## Next Steps

1. **Fix the regex pattern** to handle multiline `nn.Buffer()` calls
2. **Add verification step** to the patch script that greps for remaining `nn.Buffer` after patching
3. **Test locally** against actual TRM files before redeploying
4. **Clean up failed deployment** (delete jobs/service)
5. **Redeploy with corrected fix**
6. **Consider upstreaming fix** to TRM repository (they're using nightly PyTorch which may have deprecated this API)

---

## Appendix: Files with nn.Buffer() Calls

From grep search:
1. `models/sparse_embedding.py` (3 occurrences - 1 multiline, 2 possibly fixed)
2. `models/layers.py` (2 occurrences - both single-line, FIXED)
3. `models/recursive_reasoning/trm_hier6.py` (7 occurrences)
4. `models/recursive_reasoning/hrm.py` (2 occurrences)
5. `models/recursive_reasoning/trm_singlez.py` (1 occurrence)
6. `models/recursive_reasoning/transformers_baseline.py` (1 occurrence)
7. `models/recursive_reasoning/trm.py` (likely has some)

**Total estimated:** 16+ occurrences across 7+ files

---

## Resolution (2025-10-08, ~30 minutes after failure)

### Analysis and Fix Development

After analyzing the failure, the core issue was identified:

**Problem:** Python regex `.` metacharacter does NOT match newlines by default
**Solution:** Add `re.DOTALL` flag to make `.` match any character including newlines

### Code Changes Applied

**Updated Patch Script (in both YAML files):**

```python
# BEFORE (buggy - single-line only):
import re, glob

content = re.sub(
    r'self\.(\w+) = nn\.Buffer\((.*?), persistent=(True|False)\)',
    replace_buffer,
    content
)
```

```python
# AFTER (fixed - handles multiline):
import re, glob, subprocess, sys

# Fix pattern: self.X = nn.Buffer(Y, requires_grad=True, persistent=False)
# This needs nn.Parameter instead (handles multiline)
content = re.sub(
    r'self\.local_weights\s*=\s*nn\.Buffer\(torch\.zeros\(batch_size,\s*embedding_dim,\s*requires_grad=True\),\s*persistent=False\)',
    'self.local_weights = nn.Parameter(torch.zeros(batch_size, embedding_dim), requires_grad=True)',
    content,
    flags=re.DOTALL  # KEY FIX #1
)

# Fix pattern: self.X = nn.Buffer(Y, persistent=Z) - handles multiline
# Convert to: self.register_buffer('X', Y, persistent=Z)
def replace_buffer(match):
    var_name = match.group(1)
    value = match.group(2).strip()  # strip() to clean up multiline whitespace
    persistent = match.group(3)
    return f"self.register_buffer('{var_name}', {value}, persistent={persistent})"

content = re.sub(
    r'self\.(\w+)\s*=\s*nn\.Buffer\(\s*(.*?)\s*,\s*persistent\s*=\s*(True|False)\s*\)',
    replace_buffer,
    content,
    flags=re.DOTALL  # KEY FIX #2
)

# VERIFICATION STEP ADDED:
print("\n=== Verifying all nn.Buffer() calls were fixed ===")
result = subprocess.run(['grep', '-r', 'nn\\.Buffer', 'models/'], capture_output=True, text=True)
if 'nn.Buffer' in result.stdout:
    print(f"⚠️  CRITICAL: nn.Buffer still exists after patching!")
    print(result.stdout)
    sys.exit(1)  # FAIL FAST if patch incomplete
else:
    print("✅ Verification passed: No nn.Buffer found in models/")
```

### Key Improvements

1. **`re.DOTALL` flag** - Makes `.` match newlines, allowing pattern to span multiple lines
2. **Added `\s*` around operators** - Handles variable whitespace formatting
3. **`.strip()` on captured value** - Cleans up multiline whitespace in matched content
4. **Verification step** - Uses `grep` to ensure NO `nn.Buffer` remains after patching
5. **Fail-fast on incomplete patch** - Script exits with error if verification fails

### Files Modified

1. `/Users/alexanderhuth/samsung-to-kaggle/jobs/trm-smoke-test-coreweave.yaml`
   - Updated master job patch script (lines 80-136)
   - Updated worker job patch script (lines 238-306)

2. `/Users/alexanderhuth/samsung-to-kaggle/jobs/trm-production-16gpu.yaml`
   - Updated master job patch script (lines 80-122)
   - Updated worker job patch script (lines 238-280)

### Redeployment Process

**Step 1: Cleanup Failed Deployment**
```bash
export KUBECONFIG=~/.kube/coreweave-config
kubectl delete -f jobs/trm-smoke-test-coreweave.yaml
# Result: Service deleted, jobs already terminated (NotFound errors expected)
```

**Step 2: Redeploy with Corrected Fix**
```bash
kubectl apply -f jobs/trm-smoke-test-coreweave.yaml
# Result:
# service/trm-smoke-master created
# job.batch/trm-smoke-master created
# job.batch/trm-smoke-worker created
```

**Step 3: Monitor Deployment**
```bash
kubectl get pods -l app=trm-smoke -o wide
# Initial status:
# trm-smoke-master-cl5m7   0/1   Pending    0   10s   <none>     <none>   gd90782   <none>
# trm-smoke-worker-h4tfq   0/1   Init:0/1   0   10s   10.0.1.56  gd956ec  <none>    <none>
```

### Expected Outcome

With the corrected fix, the patch should:

1. ✅ Fix ALL single-line `nn.Buffer()` calls (previously working)
2. ✅ Fix ALL multiline `nn.Buffer()` calls (previously FAILING)
3. ✅ Convert `local_weights` to `nn.Parameter()` (previously working)
4. ✅ Verify with grep that NO `nn.Buffer` remains
5. ✅ Exit with error if any `nn.Buffer` still exists

**Success Criteria:**
- Verification step prints: `✅ Verification passed: No nn.Buffer found in models/`
- Dataset builds successfully (2 files)
- Training starts without `AttributeError: module 'torch.nn' has no attribute 'Buffer'`
- Both master and worker pods join distributed training
- W&B logging shows training progress

### Monitoring Status

**Deployment Time:** ~22:10 UTC
**Current Status:** Pods starting, background monitoring active
**Logs:** `/tmp/smoke-progress.log`

**Timeline:**
- 0-2 min: Installing dependencies
- 2-4 min: Clone TRM, apply patches, **run verification**
- 4-15 min: Build dataset
- 15-16 min: Start training (if all successful)

**Next Check:** ~5 minute mark to confirm verification step passed

---

## Status: RESOLVED – HOTPATCH REMOVED (2025-10-09)

**Final Resolution:**
- Replaced all `nn.Buffer(...)` usages in vendor code with `register_buffer(...)` directly in our repo (`trm_repo/`).
- Corrected sparse embedding optimizer wiring to include the expected parameter trio.
- Pinned upstream TinyRecursiveModels commit in all cluster jobs to prevent master/worker drift.
- Removed the inline regex hotpatch and its verification step from all Kubernetes job YAMLs.

This removes the need for any runtime patching, improves reproducibility, and aligns local, cluster, and Kaggle environments.
