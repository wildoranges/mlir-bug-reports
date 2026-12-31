> Draft, not filed. I do not plan to file it unless someone asks. F426.
> Lower because only a test pass uses `extractFixedOuterLoops`, and the result is still right when nothing divides by the step afterwards. The input is ordinary: a loop whose two bounds are equal.

# [fuzzer-found][mlir][scf] extractFixedOuterLoops creates an scf.for with step 0 for a loop whose bounds are equal

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`empty.mlir`:
```mlir
func.func @loop_with_iter_args(%buffer: memref<1024xf32>, %lb: index,
                               %ub: index, %step: index) -> f32 {
  %initial_sum = arith.constant 0.0 : f32
  %final_sum = scf.for %iv = %lb to %ub step %step
      iter_args(%sum_iter = %initial_sum) -> (f32) {
    %element = memref.load %buffer[%iv] : memref<1024xf32>
    %updated_sum = arith.addf %sum_iter, %element : f32
    scf.yield %updated_sum : f32
  }
  return %final_sum : f32
}
func.func @main() {
  %lb = arith.constant 5 : index
  %ub = arith.constant 5 : index
  %step = arith.constant 1 : index
  %buffer = memref.alloc() : memref<1024xf32>
  %one = arith.constant 1.0 : f32
  linalg.fill ins(%one : f32) outs(%buffer : memref<1024xf32>)
  %sum = call @loop_with_iter_args(%buffer, %lb, %ub, %step) : (memref<1024xf32>, index, index, index) -> f32
  vector.print %sum : f32
  return
}
```

Command:
```console
$ mlir-opt empty.mlir --test-extract-fixed-outer-loops=test-outer-loop-sizes=7
```

The first function is `@loop_with_iter_args` of `mlir/test/Transforms/parametric-tiling.mlir`, unchanged. I ran the command on the commit above.

## Expected behaviour

Every `scf.for` in the output has a step that is positive when the program runs. The documentation of the op says: "The step is required to be strictly positive."

## Actual behaviour

The step of the outer loop is `%6`, which is 0 for `%lb = %ub = 5`: `%3 = 0`, `%5 = 6 / 7 = 0`.

```mlir
    %0 = arith.subi %arg2, %arg1 : index
    %c1 = arith.constant 1 : index
    %1 = arith.subi %arg3, %c1 : index
    %2 = arith.addi %0, %1 : index
    %3 = arith.divui %2, %arg3 : index
    %c6 = arith.constant 6 : index
    %c7 = arith.constant 7 : index
    %4 = arith.addi %3, %c6 : index
    %5 = arith.divui %4, %c7 : index
    %6 = arith.muli %arg3, %5 : index
    %7 = scf.for %arg4 = %arg1 to %arg2 step %6 iter_args(%arg5 = %cst) -> (f32) {
```

Lowered from here, the program still prints 0, which is right. A pass that divides by the step breaks it. With `--scf-for-loop-peeling` in between, the program stops with a division by zero (SIGFPE):

```console
$ LOWER="--convert-linalg-to-loops --lower-affine --convert-scf-to-cf --expand-strided-metadata --lower-affine --finalize-memref-to-llvm --convert-vector-to-llvm --convert-func-to-llvm --convert-arith-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts"
$ mlir-opt empty.mlir --scf-for-loop-peeling $LOWER | mlir-runner -e main -entry-point-result=void -shared-libs=$LIB/libmlir_runner_utils.so,$LIB/libmlir_c_runner_utils.so
0
$ mlir-opt empty.mlir --test-extract-fixed-outer-loops=test-outer-loop-sizes=7 --scf-for-loop-peeling $LOWER | mlir-runner -e main -entry-point-result=void -shared-libs=$LIB/libmlir_runner_utils.so,$LIB/libmlir_c_runner_utils.so
(exit code 136)
```

The same happens for an upper bound a little below the lower one (5 to 3), and for the inner loop of `@nest_with_iter_args` in the same test file with 3 rows and 0 columns. With an upper bound further below (5 to -10) the unsigned division gives a huge step instead, and nothing divides by zero. With bounds of 5 and 25 all of the commands print 20.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `extractFixedOuterLoops`, `stripmineSink`, `ceilDivPositive`, `test-extract-fixed-outer-loops`, `extractFixedOuterLoops zero trip`, `scf.for step zero tile empty loop mlir` on 2026-12-28; no report of this bug found.
- PR #237094 fixed empty ranges in `loopUnrollByFactor`, in the same file.
- #223231 (open) reports that `emitNormalizedLoopBounds`, also in this file, computes a negative trip count for an empty loop. It names three callers; this function is not one of them.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The tile size is `ceil(numIterations / size)`, which is 0 when the two bounds are equal. The number of iterations comes from an unsigned division, so this does not hold for every reversed range:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SCF/Utils/Utils.cpp#L1460-L1477

`stripmineSink` multiplies the step by it:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SCF/Utils/Utils.cpp#L1357-L1364

**Possible fix direction (not tried):**

Use at least 1 for `iterationsPerBlock`, and a trip count of 0 when the upper bound is not above the lower one, as `loopUnrollByFactor` does.

</details>
