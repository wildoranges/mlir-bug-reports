> **Draft note (delete before filing).** Draft, not filed. Combines F074 and F075, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `--canonicalize` silently miscompiles valid IR with `memref.alloca_scope` inside `omp.teams` (data race confirmed by execution; F074) and emits invalid IR for `memref.alloca_scope` inside `omp.target` (violating `IsolatedFromAbove`; F075). Both come from the same parent walk in `AllocaScopeHoister`. What is missing is a producer: the only upstream pass that creates `memref.alloca_scope` (`--convert-scf-to-openmp`) puts it inside `omp.parallel`, which declares `AutomaticAllocationScope` and stops the hoister.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][memref] AllocaScopeHoister in --canonicalize hoists allocas out of omp.teams (data race) and omp.target (invalid IR)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

### Case 1: hoisting out of `omp.teams` (shared buffer / data race)

`omp_teams_race.mlir`:
```mlir
func.func @main() {
  %res = memref.alloc() : memref<1xi64>
  %c0 = arith.constant 0 : index
  %z = arith.constant 0 : i64
  memref.store %z, %res[%c0] : memref<1xi64>
  call @work(%res) : (memref<1xi64>) -> ()
  %r = memref.load %res[%c0] : memref<1xi64>
  vector.print %r : i64
  return
}
func.func private @work(%res: memref<1xi64>) {
  %nt = arith.constant 8 : i32
  omp.teams num_teams(to %nt : i32) {
    memref.alloca_scope {
      %a = memref.alloca() : memref<1xi64>
      %c0i = arith.constant 0 : index
      %c1i = arith.constant 1 : index
      %n = arith.constant 10000000 : index
      %zero = arith.constant 0 : i64
      %one = arith.constant 1 : i64
      memref.store %zero, %a[%c0i] : memref<1xi64>
      scf.for %k = %c0i to %n step %c1i {
        %v = memref.load %a[%c0i] : memref<1xi64>
        %v1 = arith.addi %v, %one : i64
        memref.store %v1, %a[%c0i] : memref<1xi64>
      }
      %fin = memref.load %a[%c0i] : memref<1xi64>
      %old = memref.atomic_rmw addi %fin, %res[%c0i] : (i64, memref<1xi64>) -> i64
    }
    omp.terminator
  }
  return
}
```

Commands:
```console
$ mlir-opt omp_teams_race.mlir --canonicalize
$ mlir-opt omp_teams_race.mlir --finalize-memref-to-llvm --convert-scf-to-cf --convert-to-llvm --reconcile-unrealized-casts \
  | mlir-runner -e main -entry-point-result=void -O0 -shared-libs=$LLVM_BUILD/lib/libmlir_runner_utils.so,$LLVM_BUILD/lib/libmlir_c_runner_utils.so,/usr/lib/llvm-18/lib/libomp.so
$ mlir-opt omp_teams_race.mlir --canonicalize --finalize-memref-to-llvm --convert-scf-to-cf --convert-to-llvm --reconcile-unrealized-casts \
  | mlir-runner -e main -entry-point-result=void -O0 -shared-libs=$LLVM_BUILD/lib/libmlir_runner_utils.so,$LLVM_BUILD/lib/libmlir_c_runner_utils.so,/usr/lib/llvm-18/lib/libomp.so
```

### Case 2: hoisting out of `omp.target` (invalid IR)

`omp_target.mlir`:
```mlir
func.func private @use(memref<1xf32>)
func.func @f() {
  omp.target kernel_type(generic) {
    omp.teams {
      memref.alloca_scope {
        %a = memref.alloca() : memref<1xf32>
        func.call @use(%a) : (memref<1xf32>) -> ()
      }
      omp.terminator
    }
    omp.terminator
  }
  return
}
```

Command:
```console
$ mlir-opt omp_target.mlir --canonicalize
```

Both reproducers are hand-written. I found no upstream pass that creates `memref.alloca_scope` inside `omp.teams` or `omp.target` (`--convert-scf-to-openmp` emits `memref.alloca_scope` inside `omp.parallel`, which declares `AutomaticAllocationScope`).

## Expected behaviour

- For `omp_teams_race.mlir`, the `memref.alloca` remains private to each team inside `omp.teams` (just as `--canonicalize` keeps `memref.alloca` inside `omp.parallel`), and all 8 teams independently increment their local counter `10000000` times, printing `80000000`.
- For `omp_target.mlir`, `--canonicalize` does not hoist `memref.alloca` across the `IsolatedFromAbove` boundary of `omp.target`, leaving valid IR.

## Actual behaviour

### Case 1 (`omp_teams_race.mlir`)

`--canonicalize` hoists `%alloca = memref.alloca() : memref<1xi64>` above `omp.teams`:
```mlir
    %alloca = memref.alloca() : memref<1xi64>
    omp.teams num_teams( to %c8_i32 : i32) {
      memref.store %c0_i64, %alloca[%c0] : memref<1xi64>
      scf.for %arg1 = %c0 to %c10000000 step %c1 {
        %2 = memref.load %alloca[%c0] : memref<1xi64>
        %3 = arith.addi %2, %c1_i64 : i64
        memref.store %3, %alloca[%c0] : memref<1xi64>
      }
      %0 = memref.load %alloca[%c0] : memref<1xi64>
      %1 = memref.atomic_rmw addi %0, %arg0[%c0] : (i64, memref<1xi64>) -> i64
      omp.terminator
    }
```

After lowering to LLVM IR, the `alloca i64` is emitted once in `@work` before `@__kmpc_fork_teams` and shared by all 8 teams, creating a data race. Running three times with `mlir-runner`:
- Without `--canonicalize`: `80000000`, `80000000`, `80000000`
- With `--canonicalize`: `82574049`, `60943262`, `113729208`

### Case 2 (`omp_target.mlir`)

`--canonicalize` hoists the `memref.alloca` out of `omp.target` and fails verification:
```
omp_target.mlir:7:9: error: 'func.call' op using value defined outside the region
        func.call @use(%a) : (memref<1xf32>) -> ()
        ^
omp_target.mlir:7:9: note: see current operation: "func.call"(<<UNKNOWN SSA VALUE>>) <{callee = @use}> : (memref<1xf32>) -> ()
omp_target.mlir:3:3: note: required by region isolation constraints
  omp.target kernel_type(generic) {
  ^
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `"AllocaScopeHoister"`, `"alloca_scope" canonicalize omp`, `"alloca_scope" IsolatedFromAbove` on 2026-12-29; no report of these bugs found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`AllocaScopeHoister::matchAndRewrite` walks ancestor operations until it finds one with `OpTrait::AutomaticAllocationScope`, then clones every `memref.alloca` before the outermost non-scope parent:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/MemRef/IR/MemRefOps.cpp#L512-L578

The walk never checks for `OpTrait::IsIsolatedFromAbove` or `OpTrait::HasParallelRegion` (or other multi-execution / outlining boundaries).

In `OpenMPOps.td`, `omp.parallel` declares `AutomaticAllocationScope` alongside `HasParallelRegion`, whereas `omp.teams` declares `HasParallelRegion` without `AutomaticAllocationScope`, and `omp.target` declares `IsolatedFromAbove` without `AutomaticAllocationScope`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/OpenMP/OpenMPOps.td#L224-L228
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/OpenMP/OpenMPOps.td#L273-L276
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/OpenMP/OpenMPOps.td#L1717-L1722

**Possible fix direction (not tried):**

In `AllocaScopeHoister`, refuse to hoist across any parent operation that has `OpTrait::IsIsolatedFromAbove` or `OpTrait::HasParallelRegion` (stopping/returning failure before crossing such boundaries). Independently, consider whether `omp.teams` and `omp.target` should also declare `AutomaticAllocationScope` like `omp.parallel`.

</details>
