> Draft, not filed. I do not plan to file it unless someone asks. F304.
> Lower because no pipeline was found that runs `scf-forall-to-parallel`, and nothing was found that creates an `scf.forall` without dimensions. `--canonicalize` removes such a loop. `--convert-scf-to-cf` calls the same function and gives the right result, so a fix should not make the function fail.

# [fuzzer-found][mlir][scf] scf-forall-to-parallel turns an scf.forall without dimensions into an invalid scf.parallel

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`forall.mlir`:
```mlir
func.func @zero_dims(%m: memref<f32>, %v: f32) {
  scf.forall () in () {
    memref.store %v, %m[] : memref<f32>
  }
  return
}
```

Command:
```console
$ mlir-opt forall.mlir --scf-forall-to-parallel
```

`@inline_empty_loop_with_empty_mapping` of `mlir/test/Dialect/SCF/canonicalize.mlir`, unmodified, fails in the same way after `--one-shot-bufferize=bufferize-function-boundaries`. I ran the commands on the commit above.

## Expected behaviour

The body runs once. `--canonicalize` and `--convert-scf-to-cf` both give that: only the `memref.store` is left.

## Actual behaviour

```
forall.mlir:2:3: error: 'scf.parallel' op needs at least one tuple element for lowerBound, upperBound and step
```

With `--verify-each=false` the pass succeeds and leaves an `scf.parallel` without bounds.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `scf-forall-to-parallel`, `forallToParallelLoop`, `"at least one tuple element"` on 2026-12-23; no report of this bug found.
- PR #94109 added the pass, and PR #95385 fixed how it walks nested loops.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`forallToParallelLoop` creates the `scf.parallel` without looking at the number of dimensions:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/SCF/Transforms/ForallToParallel.cpp#L35-L44

The verifier of `scf.forall` accepts a loop without dimensions, and `canonicalize.mlir` has tests for it. The verifier of `scf.parallel` requires at least one. In `--convert-scf-to-cf` the invalid op is lowered further in the same pass, so nobody sees it.

**Possible fix direction:**

Inline the body when there are no dimensions, as the canonicalization does. As a local experiment I did that. Both inputs then give valid IR, and the tests in `Dialect/{Affine,Arith,Func,GPU,Linalg,MemRef,SCF,SparseTensor,SPIRV,Tensor,Tosa,Vector,XeGPU}`, `Conversion` and `Transforms` give the same results as before. The function can also return the new `scf.parallel` to its caller. In my experiment it returns null in this case, which the transform op `transform.loop.forall_to_parallel` would have to handle.

</details>
