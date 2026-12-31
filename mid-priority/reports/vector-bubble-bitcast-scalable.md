> **Draft note (delete before filing).** Draft, not filed. F586, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `populateBubbleVectorBitCastOpPatterns` emits verifier-invalid IR on valid 2-D scalable vectors (`vector<4x[4]xf32>` / `vector<4x[8]xf16>`). Upstream invokes the pattern set via `test-vector-to-vector-lowering`, while downstream IREE invokes it in production passes (`iree-codegen-optimize-vector-transfer`, `LLVMCPU/ConvertToLLVM`, `LLVMGPU/ConvertToROCDL`); no production producer was seen to emit this exact op sequence.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][vector] BubbleDownBitCastForStridedSliceExtract and BubbleUpBitCastForStridedSliceInsert drop scalable dimension flags

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`bubble-down-scalable.mlir`:
```mlir
func.func @bubble_down_scalable_trail(%arg0: vector<4x[4]xf32>) -> vector<2x[8]xf16> {
  %0 = vector.bitcast %arg0 : vector<4x[4]xf32> to vector<4x[8]xf16>
  %1 = vector.extract_strided_slice %0 offsets = [0], sizes = [2], strides = [1] : vector<4x[8]xf16> to vector<2x[8]xf16>
  return %1 : vector<2x[8]xf16>
}
```

Command:
```console
$ mlir-opt bubble-down-scalable.mlir --pass-pipeline='builtin.module(func.func(test-vector-to-vector-lowering{unroll=false}))'
```

`bubble-up-scalable.mlir`:
```mlir
func.func @bubble_up_scalable_trail(%src: vector<2x[8]xf16>, %dst: vector<4x[8]xf16>) -> vector<4x[4]xf32> {
  %0 = vector.insert_strided_slice %src, %dst offsets = [0, 0], strides = [1, 1] : vector<2x[8]xf16> into vector<4x[8]xf16>
  %1 = vector.bitcast %0 : vector<4x[8]xf16> to vector<4x[4]xf32>
  return %1 : vector<4x[4]xf32>
}
```

Command:
```console
$ mlir-opt bubble-up-scalable.mlir --pass-pipeline='builtin.module(func.func(test-vector-to-vector-lowering{unroll=false}))'
```

Both inputs also fail with the exact same diagnostics in IREE's production pass `iree-codegen-optimize-vector-transfer` (`iree-opt`, IREE `d7527a5cff72`), which calls `vector::populateBubbleVectorBitCastOpPatterns`. Leading-dimension scalable inputs (`vector<[2]x4xf32>` / `vector<[2]x8xf16>`) fail identically.

## Expected behaviour

Either both patterns preserve `getScalableDims()` when constructing the rewritten `VectorType`s (so `bubble-down-scalable.mlir` produces `vector.extract_strided_slice ... : vector<4x[4]xf32> to vector<2x[4]xf32>` and `bubble-up-scalable.mlir` produces `vector.insert_strided_slice ... : vector<2x[4]xf32> into vector<4x[4]xf32>`), or they return `failure()` on scalable vectors as sibling `BubbleUpBitCastForInsert` already does. On the corresponding fixed-size inputs (`vector<4x4xf32>` / `vector<4x8xf16>`), both passes succeed cleanly.

## Actual behaviour

For `bubble-down-scalable.mlir`:
```
bubble-down-scalable.mlir:3:8: error: 'vector.extract_strided_slice' op expected result type to be 'vector<2x[4]xf32>'
  %1 = vector.extract_strided_slice %0 offsets = [0], sizes = [2], strides = [1] : vector<4x[8]xf16> to vector<2x[8]xf16>
       ^
bubble-down-scalable.mlir:3:8: note: see current operation: %0 = "vector.extract_strided_slice"(%arg0) <{offsets = [0], sizes = [2], strides = [1]}> : (vector<4x[4]xf32>) -> vector<2x4xf32>
```

For `bubble-up-scalable.mlir`:
```
bubble-up-scalable.mlir:3:8: error: 'vector.insert_strided_slice' op failed to verify that all of {dest, result} have same type
  %1 = vector.bitcast %0 : vector<4x[8]xf16> to vector<4x[4]xf32>
       ^
bubble-up-scalable.mlir:3:8: note: see current operation: %2 = "vector.insert_strided_slice"(%0, %1) <{offsets = [0, 0], strides = [1, 1]}> : (vector<2x4xf32>, vector<4x4xf32>) -> vector<4x[4]xf32>
```

With `--verify-each=false`, the pass exits 0 and emits the invalid ops with dropped scalable flags.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Related (different cause): open PR #206683 guards non-divisible trailing dimension assertions in these patterns and does not handle scalable dimensions.
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `BubbleDownBitCastForStridedSliceExtract`, `BubbleUpBitCastForStridedSliceInsert`, `populateBubbleVectorBitCastOpPatterns`, and `"vector.bitcast" scalable` on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`BubbleDownBitCastForStridedSliceExtract::matchAndRewrite` builds `newExtractType` with `VectorType::get(dims, castSrcType.getElementType())`, dropping `castSrcType.getScalableDims()`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/VectorTransforms.cpp#L733-L741

Similarly, `BubbleUpBitCastForStridedSliceInsert::matchAndRewrite` checks only `castSrcType.getRank() == 0` (unlike sibling `BubbleUpBitCastForInsert` at lines 768-771, which also guards `isScalable()`) and constructs both `newCastSrcType` and `newCastDstType` without passing scalable flags:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/VectorTransforms.cpp#L886-L907

**Possible fix direction (not tried):**

Pass `castSrcType.getScalableDims()` at line 737 and `insertOp.getSourceVectorType().getScalableDims()` / `insertOp.getDestVectorType().getScalableDims()` at lines 890 and 900 (or bail out when `isScalable()` is true, matching `BubbleUpBitCastForInsert`).

</details>
