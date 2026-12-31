> **Draft note (delete before filing).** Draft, not filed. F034, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `--convert-func-to-llvm` silently drops the inherent `dlti` attribute on `func.func`, causing a pass-order-dependent miscompile confirmed by execution (`2` vs `0`). The input is hand-written; no pass or frontend was found that attaches an MPI rank (or other DLTI map) to `func.func` before `--convert-func-to-llvm`. Also note that `llvm.func` does not currently declare an inherent `dlti` attribute, so the right fix may be either supporting `dlti` on `llvm.func` or diagnosing when dropping a non-empty `dlti` scope.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][FuncToLLVM] convert-func-to-llvm drops the inherent dlti attribute of func.func, changing later DLTI query results

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`dlti-func.mlir`:
```mlir
module <{dlti = #dlti.map<"MPI:comm_world_rank" = 0 : i32>}> {
  func.func @f() -> i32 attributes {dlti = #dlti.map<"MPI:comm_world_rank" = 2 : i32>} {
    %c = mpi.comm_world : !mpi.comm
    %r = mpi.comm_rank(%c) : i32
    return %r : i32
  }
  func.func @main() {
    %r = call @f() : () -> i32
    vector.print %r : i32
    return
  }
}
```

IR commands:
```console
$ mlir-opt dlti-func.mlir --canonicalize
$ mlir-opt dlti-func.mlir --convert-func-to-llvm --canonicalize
```

Execution commands (`$LLVM_BUILD` is the LLVM/MLIR build directory):
```console
$ mlir-opt dlti-func.mlir --canonicalize --convert-vector-to-llvm --convert-to-llvm --reconcile-unrealized-casts \
  | mlir-runner -e main -entry-point-result=void -shared-libs=$LLVM_BUILD/lib/libmlir_runner_utils.so,$LLVM_BUILD/lib/libmlir_c_runner_utils.so
$ mlir-opt dlti-func.mlir --convert-func-to-llvm --canonicalize --convert-vector-to-llvm --convert-to-llvm --reconcile-unrealized-casts \
  | mlir-runner -e main -entry-point-result=void -shared-libs=$LLVM_BUILD/lib/libmlir_runner_utils.so,$LLVM_BUILD/lib/libmlir_c_runner_utils.so
```

This reproducer is hand-written. In upstream tests, MPI DLTI keys appear on `module` (`mlir/test/Dialect/MPI/canonicalize.mlir`) and function-level `dlti` maps appear in DLTI query tests (`mlir/test/Dialect/DLTI/query.mlir`); no pass or frontend was found that sets an MPI rank on `func.func` before `--convert-func-to-llvm`.

## Expected behaviour

`func.func` documents that its inherent `dlti` attribute is visible to scoped DLTI queries on nested operations unless a closer scope answers the same key. Running `--convert-func-to-llvm` before `--canonicalize` should either preserve the function's `dlti` scope (so `mpi.comm_rank` still folds to `2` and the program prints `2`) or fail/diagnose if `llvm.func` cannot represent the inherent `dlti` attribute, rather than silently dropping it and letting later queries resolve to the enclosing module's value (`0`).

## Actual behaviour

With `--canonicalize` before `--convert-func-to-llvm`, `mpi.comm_rank` folds to `2 : i32`:
```mlir
module <dlti = #dlti.map<"MPI:comm_world_rank" = 0 : i32>> {
  func.func @f() -> i32 attributes {dlti = #dlti.map<"MPI:comm_world_rank" = 2 : i32>} {
    %c2_i32 = arith.constant 2 : i32
    return %c2_i32 : i32
  }
  func.func @main() {
    %0 = call @f() : () -> i32
    vector.print %0 : i32
    return
  }
}
```

With `--convert-func-to-llvm` before `--canonicalize`, `llvm.func @f` has no `dlti` attribute, so `--canonicalize` falls back to the module's `dlti` map and folds `mpi.comm_rank` to `0 : i32`:
```mlir
module <dlti = #dlti.map<"MPI:comm_world_rank" = 0 : i32>> {
  llvm.func @f() -> i32 {
    %c0_i32 = arith.constant 0 : i32
    llvm.return %c0_i32 : i32
  }
  llvm.func @main() {
    %0 = llvm.call @f() : () -> i32
    vector.print %0 : i32
    llvm.return
  }
}
```

Running both lowered modules with `mlir-runner`:
- `--canonicalize` first: prints `2`
- `--convert-func-to-llvm --canonicalize`: prints `0`

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `"convertFuncOpToLLVMFuncOp" dlti`, `convert-func-to-llvm dlti`, `llvm.func dlti`, `"MPI:comm_world_rank"` on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`func.func` declares an inherent `OptionalAttr<DLTIQueryAttr>:$dlti` attribute and documents that it participates in scoped DLTI queries:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/Func/IR/FuncOps.td#L276-L279
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/Func/IR/FuncOps.td#L305-L311

When `convertFuncOpToLLVMFuncOp` converts `func.func` to `llvm.func`, it lowers attributes through `lowerDiscardableAttrsForLLVMFunc`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/FuncToLLVM/FuncToLLVM.cpp#L480-L489

`lowerDiscardableAttrsForLLVMFunc` only inspects `funcOp->getDiscardableAttrDictionary()`, so inherent attributes such as `dlti` are dropped without a diagnostic (and `LLVM::LLVMFuncOp` has no `dlti` property or `DLTIQueryOpInterface` implementation):

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/LLVMCommon/LowerFunctionDiscardablesToLLVM.cpp#L32-L47

Subsequent scoped DLTI queries (such as `mpi::CommRankOp`'s `FoldRank` canonicalizer at `MPIOps.cpp:58-64`) walk parent operations implementing `DLTIQueryOpInterface` and query their inherent `dlti` attribute:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/DLTI/DLTI.cpp#L530-L536
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/DLTI/DLTI.cpp#L599-L606

Because `llvm.func` has no `dlti` scope, the query skips the function and returns the enclosing `module`'s entry instead.

**Possible fix direction (not tried):**

Either add an optional inherent `dlti` attribute and `DLTIQueryOpInterface` support to `llvm.func` and preserve it in `convertFuncOpToLLVMFuncOp`, or reject/diagnose converting a `func.func` with a non-empty inherent `dlti` attribute if `llvm.func` is intentionally not a DLTI query scope.

</details>
