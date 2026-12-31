> **Draft note (delete before filing).** F376, mid priority. Not filed. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: a production pass writes invalid IR for a valid cast, and `--canonicalize` makes this cast out of two that are lowered correctly. What is missing is a program: the scalable row sizes must not divide each other, such as `[4]` and `[3]`. Sizes that are powers of two always divide, and nothing was found that writes such a cast or such a pair of casts.
> It does not end in wrong code: `mlir-opt` says nothing, but `mlir-translate` rejects the module.
> IREE uses the patterns too, and its CPU pipeline runs the canonicalizer right before `iree-llvmcpu-vector-shape-cast-lowering`. These two passes reject `two-steps.mlir` on IREE `d7527a5cff72`, which has an older llvm-project. onnx-mlir gives the same output as upstream.

# [fuzzer-found][mlir][vector] Lowering a vector.shape_cast between scalable vectors cuts rows at the wrong places if neither row size divides the other (invalid LLVM IR)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`reduce.mlir`:
```mlir
func.func @f32_reduce_trailing_scalable_dim(%arg0: vector<3x[4]xf32>) -> vector<4x[3]xf32>
{
  %res = vector.shape_cast %arg0: vector<3x[4]xf32> to vector<4x[3]xf32>
  return %res: vector<4x[3]xf32>
}
```

Command:
```console
$ mlir-opt reduce.mlir --convert-vector-to-llvm --convert-ub-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts | mlir-translate --mlir-to-llvmir
```

The other direction, `increase.mlir`, with the same command:
```mlir
func.func @f32_increase_trailing_scalable_dim(%arg0: vector<4x[3]xf32>) -> vector<3x[4]xf32>
{
  %res = vector.shape_cast %arg0: vector<4x[3]xf32> to vector<3x[4]xf32>
  return %res: vector<3x[4]xf32>
}
```

`--canonicalize` also makes such a cast out of two that are lowered correctly on their own, because `vector.shape_cast` folds a cast of a cast. `two-steps.mlir`, with `--canonicalize` before `--convert-vector-to-llvm` in the same command:
```mlir
func.func @flatten_unflatten(%arg0: vector<3x[4]xf32>) -> vector<4x[3]xf32>
{
  %flat = vector.shape_cast %arg0: vector<3x[4]xf32> to vector<[12]xf32>
  %res = vector.shape_cast %flat: vector<[12]xf32> to vector<4x[3]xf32>
  return %res: vector<4x[3]xf32>
}
```

The first two functions are from `mlir/test/Dialect/Vector/vector-shape-cast-lowering-scalable-vectors.mlir`. I only changed the result type of the first one and both types of the second one: there they cast `vector<3x[4]xf32>` to `vector<6x[2]xf32>` and `vector<4x[2]xf32>` to `vector<2x[4]xf32>`. I ran the commands on the commit above.

## Expected behaviour

The cast is lowered to valid LLVM IR, or the pattern does not match and the cast stays, as for the other casts that it cannot handle.

## Actual behaviour

`mlir-opt` succeeds. `mlir-translate` rejects the first and the third file with

```
vector_extract would overrun.
vector_extract index must be a constant multiple of the result type's known minimum vector length.
vector_extract index must be a constant multiple of the result type's known minimum vector length.
```

and the second one with

```
subvector operand of vector_insert would overrun the vector being inserted into.
vector_insert index must be a constant multiple of the subvector's known minimum vector length.
vector_insert index must be a constant multiple of the subvector's known minimum vector length.
```

These are the extractions that `--convert-vector-to-llvm` writes for `reduce.mlir`:

```mlir
    %3 = llvm.extractvalue %0[0] : !llvm.array<3 x vector<[4]xf32>> 
    %4 = llvm.intr.vector.extract %3[0] : vector<[3]xf32> from vector<[4]xf32>
    %6 = llvm.intr.vector.extract %3[3] : vector<[3]xf32> from vector<[4]xf32>
    %8 = llvm.extractvalue %0[1] : !llvm.array<3 x vector<[4]xf32>> 
    %9 = llvm.intr.vector.extract %8[2] : vector<[3]xf32> from vector<[4]xf32>
    %11 = llvm.extractvalue %0[2] : !llvm.array<3 x vector<[4]xf32>> 
    %12 = llvm.intr.vector.extract %11[1] : vector<[3]xf32> from vector<[4]xf32>
```

Result row 1 has to be the last element of source row 0 and the first two of source row 1 (for `vscale` = 1). It is taken from source row 0 alone.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ScalableShapeCastOpRewritePattern`, `vector.shape_cast scalable lowering`, `vector.shape_cast scalable miscompile`, `vector.scalable.insert shape_cast`, `vector.shape_cast scalable wrong result`, `vector.scalable.insert multiple of` on 2026-12-25; no report of this bug found.
- PR #206683 (open) adds a check that the trailing sizes divide evenly to another pattern, the one that breaks down `vector.bitcast`.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`ScalableShapeCastOpRewritePattern` moves `min(source row, result row)` elements at a time. It starts a new row as soon as the next chunk reaches the end of the current one, so it assumes that the smaller row size divides the larger one:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/LowerVectorShapeCast.cpp#L379-L385

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/LowerVectorShapeCast.cpp#L433-L458

The pattern writes `vector.scalable.extract` and `vector.scalable.insert`, whose verifiers check that the position is a multiple of the subvector length. If the pattern is applied alone (`transform.apply_patterns.vector.lower_shape_cast`), `mlir-opt` therefore reports `'vector.scalable.extract' op failed to verify that position is a multiple of the result length.` `--convert-vector-to-llvm` converts these ops in the same pass, before the verifier runs, and the verifiers of `llvm.intr.vector.extract` and `llvm.intr.vector.insert` do not check the position.

**Possible fix direction:**

Return a match failure if the larger row size is not a multiple of the smaller one, or move chunks of the greatest common divisor of the two sizes, here `vector<[1]xf32>`. Then every row, of the source and of the result, is a whole number of chunks. I have not tried either.

</details>
