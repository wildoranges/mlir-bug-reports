> Draft, not filed. I do not plan to file it unless someone asks. F294.
> Lower: no ordinary pass gets there, only a transform op and a test pass. It is an assertion of the C++ library (`_GLIBCXX_ASSERTIONS`, which LLVM sets in builds with assertions); an `iree-opt` without that check unrolls the first loop correctly, because the value is not used afterwards.

# [fuzzer-found][mlir][scf] loopUnrollJamByFactor and parallelLoopUnrollByFactors dereference a step that is not constant

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`jam.mlir`:
```mlir
func.func @one_iteration(%n: index, %m: memref<?xf32>) {
  %cst = arith.constant 7.0 : f32
  %c0 = arith.constant 0 : index
  scf.for %i = %c0 to %n step %n {
    memref.store %cst, %m[%i] : memref<?xf32>
  }
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %loop = transform.structured.match ops{["scf.for"]} in %root : (!transform.any_op) -> !transform.op<"scf.for">
    transform.loop.unroll_and_jam %loop factor = 4 : !transform.op<"scf.for">
    transform.yield
  }
}
```

`parallel.mlir`:
```mlir
func.func @no_iteration(%n: index, %m: memref<16xf32>) {
  %cst = arith.constant 1.0 : f32
  scf.parallel (%i) = (%n) to (%n) step (%n) {
    memref.store %cst, %m[%i] : memref<16xf32>
    scf.reduce
  }
  return
}
```

Commands:
```console
$ mlir-opt jam.mlir --transform-interpreter
$ mlir-opt parallel.mlir --test-parallel-loop-unrolling=unroll-factors=2
```

The loops are those of `@unroll_static_trip_count_dynamic_ub_eq_step` in `mlir/test/Dialect/SCF/loop-unroll.mlir` and of `mlir/test/Conversion/SCFToSPIRV/unsupported.mlir`. I ran the commands on the commit above.

## Expected behaviour

The first loop runs once, so the factor is reduced to 1. The second one does not run. Either is unrolled or left alone.

## Actual behaviour

Both commands abort:

```
optional:477: _Tp &std::_Optional_base_impl<llvm::APInt, std::_Optional_base<llvm::APInt>>::_M_get() [_Tp = llvm::APInt, _Dp = std::_Optional_base<llvm::APInt>]: Assertion 'this->_M_is_engaged()' failed.
```

(`_Tp = long` for the second one.)

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `loopUnrollJamByFactor`, `parallelLoopUnrollByFactors`, `loop.unroll_and_jam dynamic step` on 2026-12-23; no report of this bug found.
- PR #217392 (merged) fixed the same mistake in `loopUnrollByFactor`, in the same file. The first loop above is one of its tests.
- PR #184620 (merged) fixed `loopUnrollJamByFactor` for a trip count of 0.
- #198266 (open) is about the legality of `transform.loop.unroll_and_jam`.

## AI Declaration

This bug was found by reading the code, at a place that an AI step of my automated MLIR testing tool had pointed to; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

Both functions check that the trip count is constant and then take the step as constant, too. But `%n to %n` runs 0 times and `0 to %n step %n` once, whatever `%n` is:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/SCF/Utils/Utils.cpp#L727

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/SCF/Utils/Utils.cpp#L1780-L1785

**Possible fix direction:**

In the first function the constant is only needed when the factor is larger than 1, and then the step is constant. The second one can return a match failure, as it does for other loops that it does not support. As a local experiment I did both. The first loop is then replaced by its body, the second one stays, and the tests in `Dialect/SCF` give the same result as before.

</details>
