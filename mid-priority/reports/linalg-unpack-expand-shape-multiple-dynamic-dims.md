> **Draft note (delete before filing).** Draft, not filed. F626, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `pushDownUnPackOpThroughExpandShape` produces invalid `tensor.expand_shape` IR on valid input with two dynamic dimensions in a single reassociation group. Upstream reaches the pattern via `transform.apply_patterns.linalg.data_layout_propagation` (`--transform-interpreter`), and four registered IREE passes run the same pattern (two in IREE's default codegen pipelines). Missing a real producer.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][linalg] pushDownUnPackOpThroughExpandShape drops output_shape and emits invalid tensor.expand_shape when a group has multiple dynamic dims

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux
- IREE check: `d7527a5cff72` (`iree-opt`)

## Reproducer

Caveats upfront:
- Upstream has no regular registered pass calling `populateDataLayoutPropagationPatterns`—only `transform.apply_patterns.linalg.data_layout_propagation` under `--transform-interpreter`. Four registered IREE passes run these patterns (`iree-codegen-gpu-pack-to-intrinsics`, `iree-codegen-combine-result-layout-transformation`, `iree-global-opt-data-layout-propagation`, `iree-preprocessing-convert-conv-to-channels-last`), two of which are in IREE's default codegen pipelines (`LLVMGPU`, `LLVMCPU`, `VMVX`), though whether a real compilation produces this shape before them was not checked.
- No real program or end-to-end compilation was found; no upstream or IREE test has `linalg.unpack` feeding a `tensor.expand_shape` with two or more dynamic dimensions in one reassociation group.
- It fails cleanly during IR verification rather than crashing or silently miscompiling.
- `tensor::ExpandShapeOp::build` leaving `static_output_shape` empty when shape inference fails is intentional (PR #91361); the issue here is that `pushDownUnPackOpThroughExpandShape` discards the original `output_shape` operands without guarding against multiple dynamic dimensions per group.
- By code inspection, the reverse pattern `bubbleUpPackOpThroughExpandShape` (`DataLayoutPropagation.cpp:973-975`) calls the same builder overload without `output_shape` (not run).

`two-dynamic.mlir`:
```mlir
func.func @push_down_unpack_through_expand(%5: tensor<?x32x8x8xf32>, %dim: index, %sz0: index, %sz1: index) -> tensor<?x?x256x256xf32> {
  %6 = tensor.empty(%dim) : tensor<?x256xf32>
  %unpack = linalg.unpack %5 outer_dims_perm = [0, 1] inner_dims_pos = [0, 1] inner_tiles = [8, 8] into %6 : tensor<?x32x8x8xf32> -> tensor<?x256xf32>
  %expanded = tensor.expand_shape %unpack [[0, 1, 2], [3]] output_shape [%sz0, %sz1, 256, 256] : tensor<?x256xf32> into tensor<?x?x256x256xf32>
  func.return %expanded : tensor<?x?x256x256xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%module: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %module : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %func {
      transform.apply_patterns.linalg.data_layout_propagation poison_padding = true
    } : !transform.any_op
    transform.yield
  }
}
```

Command:
```console
$ mlir-opt two-dynamic.mlir --transform-interpreter
```

The function is modified from `@push_down_unpack_through_expand` in `mlir/test/Dialect/Linalg/data-layout-propagation.mlir` (lines 1375–1380), adding a second dynamic dimension `%sz1` to the first reassociation group (`[[0, 1], [2]]` -> `[[0, 1, 2], [3]]`). The unmodified upstream function (with one dynamic dimension in the group) exits 0 under the same transform sequence. The same error also reproduces using the unmodified transform library `mlir/test/Dialect/Linalg/td/propagate-data-layout.mlir` via `-transform-preload-library` and `-transform-interpreter=entry-point=propagate_data_layout`.

## Expected behaviour

Either `pushDownUnPackOpThroughExpandShape` forwards/computes the `output_shape` operands for the new `tensor.expand_shape`, or it declines to match when a reassociation group contains more than one dynamic dimension.

## Actual behaviour

```
two-dynamic.mlir:4:15: error: 'tensor.expand_shape' op expected number of static shape dims to be equal to the output rank (6) but found 0 inputs instead
  %expanded = tensor.expand_shape %unpack [[0, 1, 2], [3]] output_shape [%sz0, %sz1, 256, 256] : tensor<?x256xf32> into tensor<?x?x256x256xf32>
              ^
two-dynamic.mlir:4:15: note: see current operation: %2 = "tensor.expand_shape"(%arg0) <{reassociation = [[0, 1, 2], [3], [4], [5]], static_output_shape = array<i64>}> : (tensor<?x32x8x8xf32>) -> tensor<?x?x32x32x8x8xf32>
```

Running with `--verify-each=false` exits 0 and leaves `%2` with an empty `static_output_shape = array<i64>` and both `%sz0` and `%sz1` dropped.

In IREE (`d7527a5cff72`), running the function alone (without the transform module) through `iree-opt` reproduces the same failure on four registered passes:
- `--pass-pipeline='builtin.module(func.func(iree-codegen-gpu-pack-to-intrinsics))'` — exact same error
- `--pass-pipeline='builtin.module(func.func(iree-global-opt-data-layout-propagation))'` — exact same error
- `--pass-pipeline='builtin.module(func.func(iree-preprocessing-convert-conv-to-channels-last))'` — exact same error
- `--pass-pipeline='builtin.module(func.func(iree-codegen-combine-result-layout-transformation))'` — `'tensor.expand_shape' op invalid dimension` followed by the same error

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `pushDownUnPackOpThroughExpandShape`, `PushDownUnPackOpThroughReshapeOp` and checked commits to `DataLayoutPropagation.cpp` on 2026-12-29; no report of this bug found.
- PR #85297 (merged 2024-03-28) added `pushDownUnPackOpThroughExpandShape` before multiple dynamic dims per reassociation group were allowed.
- PR #90040 (merged 2024-04-30) added `output_shape` to `tensor.expand_shape` to allow multiple dynamic dims per group; it added a guard in `ElementwiseOpFusion.cpp` but not in `DataLayoutPropagation.cpp`.
- PR #91361 (merged 2024-05-07) intentionally changed `ExpandShapeOp::build` to emit an empty `static_output_shape` on failed inference so verification reports the error instead of asserting.
- Issue #186830 was a similar multiple-dynamic-dims limitation in `expand-strided-metadata`; PR #187844 refactored that lowering to use `output_shape` directly, and #186830 was closed as fixed by #187844.
- Issue #239278 / PR #245037 hits the same verifier error message in `tosa-to-linalg` (different root cause and file).

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`pushDownUnPackOpThroughExpandShape` creates the new `tensor.expand_shape` using the builder overload without `output_shape`, never inspecting `expandOp.getMixedOutputShape()`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Linalg/Transforms/DataLayoutPropagation.cpp#L1098-L1102

That builder calls `inferOutputShape` -> `inferExpandShapeOutputShape`, which returns `std::nullopt` as soon as a reassociation group contains more than one dynamic dimension, leaving `static_output_shape` empty so `ExpandShapeOp::verify` rejects it:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Tensor/IR/TensorOps.cpp#L2020-L2031
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Arith/Utils/Utils.cpp#L51-L60
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Tensor/IR/TensorOps.cpp#L2138-L2142

By code inspection, `bubbleUpPackOpThroughExpandShape` calls the same `ExpandShapeOp::create` overload without `output_shape` (not run):

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Linalg/Transforms/DataLayoutPropagation.cpp#L973-L975

**Possible fix direction (not tried):**

Return `failure()` when any reassociation group of `newExpandType` has more than one dynamic dimension, or compute and pass the new `output_shape` from `expandOp.getMixedOutputShape()` (taking care with SSA dominance since the new op is inserted at `unPackOp`'s location).

</details>
