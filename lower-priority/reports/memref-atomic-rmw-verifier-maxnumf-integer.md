> Draft, not filed. I do not plan to file it unless someone asks.

# [fuzzer-found][mlir][memref] memref.atomic_rmw verifier accepts maxnumf and minnumf on integers (finalize-memref-to-llvm then builds an invalid llvm.atomicrmw)

## LLVM version and environment

- Commit: `4c1d8c919dca9542fa703245445f8c8523a44d61` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`repro.mlir`:
```mlir
func.func @atomic_maxnumf_i32(%m: memref<10xi32>, %v: i32, %i: index) -> i32 {
  %r = memref.atomic_rmw maxnumf %v, %m[%i] : (i32, memref<10xi32>) -> i32
  return %r : i32
}
```

`maximumf.mlir` is the same function with `maximumf`.

Commands:
```console
$ mlir-opt repro.mlir -o /dev/null && echo verifies
$ mlir-opt repro.mlir --finalize-memref-to-llvm
$ mlir-opt maximumf.mlir
```

I ran these commands on the commit above. The input is hand-written. In upstream, OpenACC reductions map their operator to these two kinds without looking at the type (`OpenACCUtilsReduction.cpp`; a TODO in `OpenACCOps.td` asks for that check). I have only read that path, not run it.

## Expected behaviour

The verifier should reject `repro.mlir`, as it rejects `maximumf.mlir`.

## Actual behaviour

```console
$ mlir-opt repro.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt repro.mlir --finalize-memref-to-llvm
repro.mlir:2:8: error: 'llvm.atomicrmw' op expected LLVM IR floating point type
  %r = memref.atomic_rmw maxnumf %v, %m[%i] : (i32, memref<10xi32>) -> i32
       ^
repro.mlir:2:8: note: see current operation: %4 = "llvm.atomicrmw"(%3, %arg1) <{bin_op = 13 : i64, ordering = 6 : i64}> : (!llvm.ptr, i32) -> i32
$ mlir-opt maximumf.mlir
maximumf.mlir:2:8: error: 'memref.atomic_rmw' op with kind 'maximumf' expects a floating-point type
  %r = memref.atomic_rmw maximumf %v, %m[%i] : (i32, memref<10xi32>) -> i32
       ^
maximumf.mlir:2:8: note: see current operation: %0 = "memref.atomic_rmw"(%arg1, %arg0, %arg2) <{kind = 4 : i64}> : (i32, memref<10xi32>, index) -> i32
```

`minnumf` behaves in the same way. `maxnumf` on `f32` is lowered correctly.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `atomic_rmw maxnumf`, `memref.atomic_rmw verifier`, `atomicrmw expected floating point type` on 2026-12-22; no report of this bug found.
- PR #139045 (2025-05) added the lowering of the two kinds, and PR #151701 (2025-08) added `xori` to this verifier. Neither added `maxnumf` and `minnumf` to the verifier.
- Same class, another op: #249674 (`vector.multi_reduction` verifier, closed).

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`maxnumf` and `minnumf` are in neither group of the verifier and reach the `default` case:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/MemRef/IR/MemRefOps.cpp#L4094-L4122

`affine.parallel` checks the same enum with both kinds in the floating-point group:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/Affine/IR/AffineOps.cpp#L4258-L4274

**Possible fix direction (hypothesis):**

Add `maxnumf` and `minnumf` to the floating-point group.

</details>
