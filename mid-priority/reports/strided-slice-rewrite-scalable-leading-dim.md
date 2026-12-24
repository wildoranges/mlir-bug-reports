> **Draft note (delete before filing).** F317, mid priority. Not filed. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `convert-vector-to-llvm` is in many pipelines, the input is valid, and the output is wrong. But no pipeline was found that brings such an op to this pass. The IREE pass `iree-llvmgpu-vector-lowering` creates these slices from an unmodified upstream test with a scalable `vector.scan`, but it is a GPU pass, and GPU targets have no scalable vectors.
> The wrong rows are read from the output; nothing was executed. Vectors with a scalable leading dimension cannot be lowered to machine code today, except by ArmSME, and with a `vscale` of 1 the result is right.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][vector] The rewrites of insert_strided_slice and extract_strided_slice handle only the first rows of a scalable leading dimension (silently wrong in --convert-vector-to-llvm)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`insert.mlir`:
```mlir
func.func @insert_strided_slice_f32_2d_into_2d_scalable(%a: vector<[2]x2xf32>, %b: vector<[2]x4xf32>) -> vector<[2]x4xf32> {
  %0 = vector.insert_strided_slice %a, %b offsets = [0, 2], strides = [1, 1] : vector<[2]x2xf32> into vector<[2]x4xf32>
  return %0 : vector<[2]x4xf32>
}
```

Command:
```console
$ mlir-opt insert.mlir --convert-vector-to-llvm
```

The function follows `@insert_strided_slice_f32_2d_into_2d_scalable` of `mlir/test/Conversion/VectorToLLVM/vector-to-llvm.mlir`; I moved the scalable dimension to the front. I ran the command on the commit above.

## Expected behaviour

All `2 * vscale` rows are updated, or the op stays as it is.

## Actual behaviour

The pass succeeds, but only rows 0 and 1 are updated:

```mlir
    %0 = vector.extract %arg0[0] : vector<2xf32> from vector<[2]x2xf32>
    %1 = vector.extract %arg1[0] : vector<4xf32> from vector<[2]x4xf32>
    ...
    %4 = vector.insert %3, %arg1 [0] : vector<4xf32> into vector<[2]x4xf32>
    %5 = vector.extract %arg0[1] : vector<2xf32> from vector<[2]x2xf32>
    %6 = vector.extract %arg1[1] : vector<4xf32> from vector<[2]x4xf32>
    ...
    %9 = vector.insert %8, %4 [1] : vector<4xf32> into vector<[2]x4xf32>
    return %9 : vector<[2]x4xf32>
```

With a `vscale` of 2, rows 2 and 3 keep the old values of `%arg1`. `vector.extract_strided_slice` has the same problem; there the other rows are 0. I read this from the output and did not execute it.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ConvertSameRankInsertStridedSliceIntoShuffle`, `DecomposeNDExtractStridedSlice`, `insert_strided_slice scalable`, `extract_strided_slice scalable leading` on 2026-12-23; no report of this bug found.
- PR #124861 (merged) made the insert pattern refuse scalable vectors, but only those of rank 1.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`ConvertSameRankInsertStridedSliceIntoShuffle` takes the number of rows from the static shape and unrolls over it. The check for scalable vectors in front of it is only for rank 1:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/VectorInsertExtractStridedSliceRewritePatterns.cpp#L101-L121

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/VectorInsertExtractStridedSliceRewritePatterns.cpp#L154-L159

`DecomposeNDExtractStridedSlice` does the same with the first entry of `sizes`:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/VectorInsertExtractStridedSliceRewritePatterns.cpp#L288-L317

The verifier requires that a slice has the whole scalable dimension, so the ops are valid.

**Possible fix direction:**

Do not match when the leading dimension is scalable. As a local experiment I did that. The ops then stay, and the tests in `Dialect/{Affine,Arith,Func,GPU,Linalg,MemRef,SCF,SparseTensor,SPIRV,Tensor,Tosa,Vector,XeGPU}`, `Conversion` and `Transforms` give the same results as before.

</details>
