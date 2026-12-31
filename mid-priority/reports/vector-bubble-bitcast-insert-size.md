> **Draft note (delete before filing).** Draft, not filed. F578, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `BubbleUpBitCastForStridedSliceInsert` asserts (`VectorType::get` on a zero-sized dim or downstream assert) or emits verifier-invalid `vector.bitcast` on legal ordinary 2-D `f16`/`f32` vectors. Upstream invokes `populateBubbleVectorBitCastOpPatterns` via `test-vector-to-vector-lowering`, while downstream IREE runs it in production passes (`iree-codegen-optimize-vector-transfer`, `LLVMCPU/ConvertToLLVM`, `LLVMGPU/ConvertToROCDL`); no production producer was seen to emit this op sequence.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][vector] BubbleUpBitCastForStridedSliceInsert checks total element count instead of trailing dimension, crashing or emitting invalid bitcast

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`odd-last-dim-1.mlir` (crashes directly in `VectorType::get` with a 0-sized dimension):
```mlir
func.func @bubble_up_2d_odd_1(%dst: vector<2x8xf16>, %src: vector<2x1xf16>) -> vector<2x4xf32> {
  %0 = vector.insert_strided_slice %src, %dst offsets = [0, 2], strides = [1, 1] : vector<2x1xf16> into vector<2x8xf16>
  %1 = vector.bitcast %0 : vector<2x8xf16> to vector<2x4xf32>
  return %1 : vector<2x4xf32>
}
```

Command:
```console
$ mlir-opt odd-last-dim-1.mlir --pass-pipeline='builtin.module(func.func(test-vector-to-vector-lowering{unroll=false}))'
```

`odd-last-dim-3.mlir` (emits a verifier-invalid `vector.bitcast` without hitting any assertion):
```mlir
func.func @bubble_up_2d_odd_3(%dst: vector<2x8xf16>, %src: vector<2x3xf16>) -> vector<2x4xf32> {
  %0 = vector.insert_strided_slice %src, %dst offsets = [0, 2], strides = [1, 1] : vector<2x3xf16> into vector<2x8xf16>
  %1 = vector.bitcast %0 : vector<2x8xf16> to vector<2x4xf32>
  return %1 : vector<2x4xf32>
}
```

Command:
```console
$ mlir-opt odd-last-dim-3.mlir --pass-pipeline='builtin.module(func.func(test-vector-to-vector-lowering{unroll=false}))'
```

Both inputs also fail identically in IREE's production pass `iree-codegen-optimize-vector-transfer` (`iree-opt`, IREE `d7527a5cff72`), which calls `vector::populateBubbleVectorBitCastOpPatterns`. With `vector<2x5xf16>`, the truncated `vector.bitcast` (`vector<2x5xf16> -> vector<2x2xf32>`) immediately triggers the assertion in `BubbleUpBitCastForInsert` (`castSrcLastDim % castDstLastDim == 0`).

## Expected behaviour

`BubbleUpBitCastForStridedSliceInsert` should fail to match and leave the valid IR unchanged whenever `insertOp.getSourceVectorType().getShape().back()` is not divisible by `shrinkRatio`, matching the existing 1-D upstream tests `@bubble_up_bitcast_in_strided_slice_insert_odd_shape` and `@bubble_up_bitcast_in_strided_slice_insert_larger_odd_shape` in `mlir/test/Dialect/Vector/vector-transforms.mlir`. With an even trailing dimension (`vector<2x4xf16>`), the pass rewrites the op and exits 0.

## Actual behaviour

For `odd-last-dim-1.mlir`:
```
<unknown>:0: error: vector types must have positive constant sizes but got 2, 0
StorageUniquerSupport.h:180: ... Assertion `succeeded( ConcreteT::verifyInvariants(getDefaultDiagnosticEmitFn(ctx), args...))' failed.
```

For `odd-last-dim-3.mlir`:
```
odd-last-dim-3.mlir:3:8: error: 'vector.bitcast' op source/result bitwidth of the minor 1-D vectors must be equal
  %1 = vector.bitcast %0 : vector<2x8xf16> to vector<2x4xf32>
       ^
odd-last-dim-3.mlir:3:8: note: see current operation: %0 = "vector.bitcast"(%arg1) : (vector<2x3xf16>) -> vector<2x1xf32>
```

With `--verify-each=false`, `odd-last-dim-3.mlir` exits 0 and emits the invalid `"vector.bitcast"(%arg1) : (vector<2x3xf16>) -> vector<2x1xf32>`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Related (distinct bug): open issue #206090 and PR #206683 concern input `vector.bitcast` ops whose own trailing dimensions do not divide (e.g. `vector<16xi3> -> vector<3xi16>`). Here the input `vector.bitcast` is evenly divisible (`8 % 4 == 0`), and PR #206683 does not touch line 875.
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `BubbleUpBitCastForStridedSliceInsert`, `"getNumElements() % numElements"`, `bubble_up_bitcast_in_strided_slice_insert`, `"insert_strided_slice" "vector.bitcast" shrinkRatio OR odd`, and `"castSrcLastDim % castDstLastDim == 0"` on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`BubbleUpBitCastForStridedSliceInsert::matchAndRewrite` checks divisibility of the source's total element count `getNumElements() % numElements != 0`, then truncates the trailing dimension `srcDims.back() = srcDims.back() / shrinkRatio`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/VectorTransforms.cpp#L871-L895

For 1-D inputs `getNumElements()` equals `getShape().back()`, so the existing 1-D tests (`vector<1xf16>`, `vector<3xf16>`) are rejected. For multi-D inputs with an even outer dimension and an odd trailing dimension (`vector<2x1xf16>`, `vector<2x3xf16>`, `vector<2x5xf16>`), the total element count is divisible by `2`, so the guard passes and the integer division produces `0` (crashing `VectorType::get`), `1` (emitting an invalid 48-bit-to-32-bit `vector.bitcast`), or `2` (emitting an invalid 80-bit-to-64-bit `vector.bitcast` that then asserts in `BubbleUpBitCastForInsert`).

**Possible fix direction (not tried):**

Check `insertOp.getSourceVectorType().getShape().back() % shrinkRatio != 0` at line 875 instead of `getNumElements() % numElements != 0`.

</details>
