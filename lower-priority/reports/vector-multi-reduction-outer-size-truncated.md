> Draft, not filed. I do not plan to file it unless someone asks. F379.
> Lower because of the sizes: the outer dimension needs 2^31 or more rows (16 GiB in the first reproducer), and no real program was found. The unrolling takes too much memory long before that, so the right behaviour is to leave such an op alone.
> The IREE passes `iree-spirv-final-vector-lowering` and `iree-llvmcpu-virtual-vector-lowering` use the same patterns; on IREE `d7527a5cff72` they have the same problem.

# [fuzzer-found][mlir][vector] Unrolling vector.multi_reduction truncates the outer size to 32 bits (the reduction is dropped, or the pass aborts, for 2^31 rows and more)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`outer.mlir`:
```mlir
func.func @main() {
  %src = arith.constant dense<0.0> : vector<2147483648x2xf32>
  %acc = arith.constant dense<1.0> : vector<2xf32>
  %0 = vector.multi_reduction <mul>, %src, %acc [0] : vector<2147483648x2xf32> to vector<2xf32>
  vector.print %0 : vector<2xf32>
  return
}
```

`inner.mlir`:
```mlir
func.func @inner_reduction_2d(%arg0: vector<2147483648x4xf32>, %acc: vector<2147483648xf32>) -> vector<2147483648xf32> {
  %0 = vector.multi_reduction <mul>, %arg0, %acc [1] : vector<2147483648x4xf32> to vector<2147483648xf32>
  return %0 : vector<2147483648xf32>
}
```

Commands:
```console
$ mlir-opt outer.mlir --lower-vector-multi-reduction --convert-vector-to-scf --convert-scf-to-cf --convert-vector-to-llvm --convert-arith-to-llvm --convert-cf-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts | mlir-runner -e main -entry-point-result=void -shared-libs=$LLVM_BUILD/lib/libmlir_runner_utils.so,$LLVM_BUILD/lib/libmlir_c_runner_utils.so
$ mlir-opt inner.mlir --lower-vector-multi-reduction="lowering-strategy=inner-reduction"
```

The reductions are those of `@inner_parallel_2d` and `@inner_reduction_2d` in `mlir/test/Dialect/Vector/vector-multi-reduction-unroll.mlir`. In `inner.mlir` I only changed the outer size. In `outer.mlir` I also gave the reduction constant operands and printed the result. I ran the commands on the commit above.

## Expected behaviour

The first program multiplies 1 by zeros, so the result is `( 0, 0 )`. The program with 4 rows instead of 2147483648 prints that. If the pass cannot unroll that many rows, it should leave the op as it is or report an error.

## Actual behaviour

The first program prints `( 1, 1 )`: the pass removes the reduction, and what is printed is the unchanged accumulator.

The second command aborts:

```
LLVM ERROR: SmallVector unable to grow. Requested capacity (18446744071562067968) is larger than maximum value for size type (4294967295)
```

Larger sizes wrap to other values:

- with 4294967300 (2^32 + 4) rows in the first form, only the first 4 rows are reduced (seen in the output for a function with vector arguments; with the zeros above, 4 rows give the right result by accident);
- with 4294967296 (2^32) rows in the second form, the result is a constant zero vector, and neither the source nor the accumulator is read.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `TwoDimMultiReductionToElementWise`, `vector.multi_reduction overflow int`, `vector.multi_reduction int64 truncated`, `lower-vector-multi-reduction large`, `vector.multi_reduction outerDim int64_t` on 2026-12-25; no report of this bug found.
- PR #224174 (merged 2026-12-21) made the same two patterns reject a scalable outer dimension. The commit above contains it.
- PR #188782 (merged 2026-04-16) fixed a truncation to 32 bits of the same kind in the lowering of vector masks.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

Both patterns store the `int64_t` size in an `int` and use it as the bound of the loop that unrolls the rows:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/LowerVectorMultiReduction.cpp#L354-L357

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/LowerVectorMultiReduction.cpp#L417-L424

2^31 becomes −2^31, so the first loop does not run and the result stays the accumulator. In the second pattern the negative value is also the size of a `SmallVector`. That vector is not used afterwards.

**Possible fix direction:**

I did not compile a fix. Using `int64_t` and removing the unused vector avoids the wrong result, but the patterns would then write two or more ops for each of 2^31 rows. A bound on the outer size, with `notifyMatchFailure` above it, looks better.

</details>
