> **Draft note (delete before filing).** Draft, not filed. F385, mid priority. Not filed. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `convert-vector-to-llvm` is in many pipelines and asserts on valid IR, but no program or frontend was found that takes a slice of a vector with unsigned elements. I found no documented precondition that excludes them. The maintainers may answer that unsigned vector elements are not supported here; then the patterns should still not assert.
> [F386](../../lower-priority/reports/break-down-vector-bitcast-unsigned-elements.md) (lower priority) is the same kind of assertion in the rewrite of `vector.bitcast`. It needs a change of its own.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][vector] The rewrites of vector.extract_strided_slice assert on unsigned and signed integer elements (mlir-opt --convert-vector-to-llvm crashes)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`slice.mlir`:
```mlir
func.func @extract_strided_slice_index_1d_from_1d(%arg0: vector<4xui32>) -> vector<2xui32> {
  %0 = vector.extract_strided_slice %arg0 offsets = [2], sizes = [2], strides = [1] : vector<4xui32> to vector<2xui32>
  return %0 : vector<2xui32>
}
```

Command:
```console
$ mlir-opt slice.mlir --convert-vector-to-llvm
```

This is `@extract_strided_slice_index_1d_from_1d` of `mlir/test/Conversion/VectorToLLVM/vector-to-llvm.mlir`. I only changed the element type from `index` to `ui32`. With `si32` it is the same. I ran the commands on the commit above.

An unmodified upstream test gives this assertion, too:

```console
$ mlir-opt mlir/test/Integration/Dialect/Vector/CPU/reductions-ui4.mlir --pass-pipeline="builtin.module(test-convert-to-spirv{convert-gpu-modules=true nest-in-gpu-module=true run-signature-conversion=true run-vector-unrolling=true})"
```

The test has no slices. The pass creates them when it unrolls `vector.reduction`; with `run-vector-unrolling=false` it succeeds. The test does not run this pass itself.

## Expected behaviour

The slice becomes a shuffle, as it does for `i32` and `index`. Or the pattern does not match. `convert-vector-to-llvm` does lower `vector.shape_cast` and `vector.shuffle` of `ui32` vectors.

## Actual behaviour

```
VectorInsertExtractStridedSliceRewritePatterns.cpp:296: virtual LogicalResult DecomposeNDExtractStridedSlice::matchAndRewrite(ExtractStridedSliceOp, PatternRewriter &) const: Assertion `elemType.isSignlessIntOrIndexOrFloat()' failed.
```

IREE uses these patterns in its own passes: `iree-spirv-initial-vector-lowering` asserts on the unmodified `reductions-ui4.mlir` (checked with IREE `d7527a5cff72`).

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `DecomposeNDExtractStridedSlice`, `vector.extract_strided_slice unsigned crash`, `isSignlessIntOrIndexOrFloat vector`, `vector.extract_strided_slice ui32`, `vector unsigned element convert-vector-to-llvm crash`, `vector.extract_strided_slice crash` on 2026-12-25; no report of this bug found.
- PR #221800 (open) adds signed and unsigned elements to operations on `gpu.mma_matrix`. It does not touch these patterns.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`DecomposeNDExtractStridedSlice` asserts before it checks that there is more than one offset, so it also asserts for slices that it does not handle:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/VectorInsertExtractStridedSliceRewritePatterns.cpp#L294-L306

`Convert1DExtractStridedSliceIntoShuffle` has an assertion with the same condition, but it creates only a `vector.shuffle`. The IREE pass `iree-convert-to-llvm` stops at this one:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/VectorInsertExtractStridedSliceRewritePatterns.cpp#L205-L209

`arith.constant` accepts only signless integers, so removing the assertion in `DecomposeNDExtractStridedSlice` is not enough: it creates a zero constant of the element type.

**Possible fix direction (not tried):**

Remove the assertion from `Convert1DExtractStridedSliceIntoShuffle`. In `DecomposeNDExtractStridedSlice`, check for the single offset first. For more offsets, return failure for these element types, or start from `ub.poison` instead of the zero constant, because every element is written afterwards.

</details>
