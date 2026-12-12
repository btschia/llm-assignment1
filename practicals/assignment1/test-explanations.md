# Student tests: explanations and bug demonstration

The tests are in `tests/test_student.py`. Run them with:

```sh
cd practicals
.venv/bin/python -m pytest assignment1/tests -q
```

The supplied tests only check shapes, dtypes and that the loss and gradient norm are
finite. The tests below check *values*: that the model is causal, that the targets are
correctly aligned, that the update uses the clipped gradient, and that the
separate-weights modification is correct.

## 1. `test_future_tokens_do_not_change_past_logits` (causal masking)

**Input and expected result.**
- Setup: a tiny random model (vocab 32, context *T* = 8) gets a batch of token IDs.
- For every cut point *k* = 1 … 7, the test feeds the same batch again with every
  token from position *k* onward replaced.
- Expected: in a causal model, the logits at position *i* depend only on tokens 0..*i*,
  so positions 0 … *k*−1 must be **exactly unchanged** (within 1e-6).
- The test also checks that positions *k* … 7 *do* change. Without this, a model that
  ignores its input would pass.
- Why every *k*: a leak "position *i* sees a later position *j*" only shows up if the
  cut lies between them (*i* < *k* ≤ *j*). The cut *k* = *i*+1 always does, so the loop
  covers every pair of positions. A single cut, e.g. *k* = 5, would miss a leak from 3
  into 2, because neither token changes.

**Bugs it catches:**
- a missing mask;
- a mask pointing the wrong way (`tril` instead of `triu`, see demonstration);
- an off-by-one mask that lets position *i* see *i+1*;
- a mask applied after the softmax instead of before;
- a leak between a single pair of positions anywhere in the sequence;
- `diagonal=0`, which masks the token itself, so the first row becomes all `-inf`,
  producing NaN.

**What it misses:**
- Bugs that keep causality intact but compute wrong values, such as wrong score
  scaling (`1/D` instead of `1/√D`), a wrong RoPE rotation or a missing residual
  connection.
- Leaks *between sequences* in a batch. Every sequence is changed at the same
  positions, so if sequence 0 could read sequence 1 (e.g. a normalisation computed
  across the batch), its earlier positions would still look unchanged.
- Problems that occur only in other settings: the test runs at length 8, in float32,
  on the CPU. A bug that appears only under bfloat16 autocast on the GPU, or only for
  longer sequences, goes unnoticed.

## 2. `test_targets_are_next_tokens_in_order` (target alignment)

**Input and expected result.**
- Random token windows of shape `[3, 9]` must split into inputs `windows[:, :-1]` and
  targets `windows[:, 1:]`.
- In particular, the target at position *t* equals the input at position *t+1*.
- The smallest window, `[[7, 9]]`, must give input `[[7]]` and target `[[9]]`.
- Random IDs are used instead of `arange`, so a reversed or shuffled split cannot pass
  by accident.

**Bugs it catches:**
- swapped inputs and targets;
- no shift (the model predicts its own input, a trivial task);
- a shift by two;
- reversed or shuffled order;
- cutting the wrong end;
- a changed dtype or device.

**What it misses:**
- A second shift somewhere else, e.g. inside `GPT.forward` or the loss. This test
  only checks `make_targets`.
- How the trainer samples windows from the token stream.

## 3. `test_train_step_returns_unclipped_norm_and_applies_clipped_update` (one update)

**Input and expected result.**
- Setup: a tiny model whose weights are multiplied by 10, so the gradient norm is
  well above 1 and clipping actually happens.
- Reference: the gradient *g* and its norm ‖*g*‖ are computed on a `deepcopy`.
- Run: one `train_step` with plain SGD (learning rate 0.1, no momentum).
- Expected:
  - the returned loss equals the loss **before** the update;
  - the returned `grad_norm` equals ‖*g*‖, the norm **before** clipping;
  - every parameter equals `p − 0.1 · g / ‖g‖`, i.e. it moved by exactly the clipped
    gradient.

**Bugs it catches:**
- returning the norm after clipping (which is ≤ 1);
- no clipping, or clipping after `optimizer.step()`;
- a different clip threshold;
- not calling `optimizer.step()`;
- returning the loss of a second forward pass after the update;
- returning tensors instead of Python floats.

**What it misses:**
- A missing `optimizer.zero_grad()`. The test performs a single step on a fresh
  model, whose gradients start as `None`, so leftover gradients cannot accumulate.
  Two consecutive steps would be needed.
- Missing `model.train()`. The model has no dropout, so train and eval mode compute
  the same thing.
- Misuse of the precision context: the test passes `nullcontext()`.

## 4. `test_separate_output_weights_ablation` (the modification)

**Input and expected result.**
- Setup: two tiny models built with the same seed, one tied and one with
  `output_weights="separate"`.
- Expected:
  - the default is tied, with no extra parameters;
  - the separate model has exactly `vocab × width` more parameters;
  - every shared weight is bit-identical to the tied model, so the initialisation was
    not shifted;
  - the output matrix is a different tensor from the embedding, with different values;
  - doubling the output matrix doubles the logits, so the logits really come from that
    matrix;
  - one training step changes both matrices, by different amounts.

**Bugs it catches:**
- Creating the new layer in a way that consumes random numbers before the other
  weights are initialised. All shared weights would then change and the comparison
  with the baseline would no longer be paired.
- Hidden tying (`self.output.weight = self.embedding.weight`).
- Still computing logits from the embedding.
- A wrong matrix shape.
- Accidentally changing the default to separate weights.

**What it misses:**
- Whether the separate model *trains well*. For example, a bad initialisation scale
  for the new matrix would still pass.
- Weight-decay grouping in the optimizer.
- Loading checkpoints of the separate model with older code.

## Bug demonstration (test 1)

The complete, unedited files are in [`bug-demo/`](bug-demo/):
- [`bug.diff`](bug-demo/bug.diff): the bug's code change;
- [`output-with-bug.txt`](bug-demo/output-with-bug.txt): the failing test;
- [`output-supplied-tests-with-bug.txt`](bug-demo/output-supplied-tests-with-bug.txt):
  the supplied tests, which still pass with the bug;
- [`output-after-fix.txt`](bug-demo/output-after-fix.txt): the passing test after the fix.

The corrected code is the submitted [`code/model.py`](code/model.py). The bug was
introduced in a temporary copy of the code. Below are excerpts.

**The bug.** The causal mask points the wrong way: it hides the *past* and lets every
position see the *future*.

```diff
--- code/model.py
+++ code/model.py
@@ -68,7 +68,7 @@
         scores = q @ k.transpose(-2, -1) / math.sqrt(D)
 
         # 5. Causal mask: position i may only see j <= i
-        future = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
+        future = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=-1)
         scores = scores.masked_fill(future, float("-inf"))
```

The 4 supplied tests still pass with this bug (`4 passed`): shapes and a finite loss
are unaffected.

**Output with the bug** (excerpt; tensor printout omitted):

```
$ python -m pytest tests/test_student.py::test_future_tokens_do_not_change_past_logits
>               assert torch.allclose(before[:, :k], after[:, :k], atol=1e-6), \
E               AssertionError: cut k=1: earlier positions changed when only later tokens changed: future leaks into the past
E               assert False
tests/test_student.py:41: AssertionError
FAILED tests/test_student.py::test_future_tokens_do_not_change_past_logits - ...
============================== 1 failed in 2.49s ===============================
```

The test fails at the very first cut (*k* = 1): position 0 already sees the future.

**A leak only the loop can catch.** As a second check, a mask that lets only position 2
see position 3 (`future[2, 3] = False`) was tried. With a single cut at *k* = 5 it would
pass. The loop catches it at *k* = 3:

```
E               AssertionError: cut k=3: earlier positions changed when only later tokens changed: future leaks into the past
```

**Fix:** restore `torch.triu(..., diagonal=1)`, the version in the submitted
`code/model.py`.

**Output after the fix:**

```
$ python -m pytest tests/test_student.py::test_future_tokens_do_not_change_past_logits
tests/test_student.py .                                                  [100%]
============================== 1 passed in 1.20s ===============================
```
