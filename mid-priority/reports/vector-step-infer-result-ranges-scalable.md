> **Draft note (delete before filing).** Draft, not filed. F174, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: silent wrong constant folded by `--int-range-optimizations` (plain in the pass output and shown by `mlir-runner`), but the reproducer is hand-written and no upstream producer was found whose scalable `vector.step` feeds a range-folded branch.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][Vector] StepOp::inferResultRanges leaves scalable vector results unset, so int-range-optimizations folds scf.if to the wrong branch

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`step-if.mlir`:
```mlir
llvm.func @printI64(i64)
func.func @main() {
  %c5 = arith.constant 5 : i32
  %step = vector.step : vector<[4]xi32>
  %e = vector.extract %step[0] : i32 from vector<[4]xi32>
  %cond = arith.cmpi slt, %e, %c5 : i32
  %r = scf.if %cond -> (i32) {
    scf.yield %e : i32
  } else {
    scf.yield %c5 : i32
  }
  %w = arith.extsi %r : i32 to i64
  llvm.call @printI64(%w) : (i64) -> ()
  return
}
```

Commands:
```console
$ mlir-opt step-if.mlir --int-range-optimizations
$ mlir-opt step-if.mlir --int-range-optimizations --convert-scf-to-cf --convert-to-llvm --reconcile-unrealized-casts \
  | mlir-runner -e main -entry-point-result=void \
    -shared-libs=$LLVM_BUILD/lib/libmlir_c_runner_utils.so,$LLVM_BUILD/lib/libmlir_runner_utils.so
```

This reproducer is hand-written.

## Expected behaviour

Under the semantics of `vector.step`, lane `0` of `vector<[4]xi32>` is `0`, so `0 < 5` is true and the `scf.if` yields `0` (not `5`). `--int-range-optimizations` must not fold the `scf.if` to `5`.

Control: replacing `vector<[4]xi32>` with a fixed `vector<4xi32>` keeps the `scf.if` with condition `true` yielding `%1` (`vector.extract %0[0]`) under `--int-range-optimizations`, and lowering and running it with `mlir-runner` prints `0`. (Without `--int-range-optimizations`, `step-if.mlir` retains `llvm.intr.stepvector : vector<[4]xi32>` and the conditional branch; x86_64 codegen does not execute the unoptimized scalable vector directly.)

## Actual behaviour

`--int-range-optimizations` folds the entire `scf.if` to the else-branch constant `5`:

```mlir
module {
  llvm.func @printI64(i64)
  func.func @main() {
    %c5_i64 = arith.constant 5 : i64
    llvm.call @printI64(%c5_i64) : (i64) -> ()
    return
  }
}
```

Lowering and running with `mlir-runner` prints:

```
5
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `StepOp inferResultRanges` and `vector.step int-range-optimizations`, and checked commits to `mlir/lib/Dialect/Vector/IR/VectorOps.cpp` since 2026-11-16 on 2026-12-29; no report of this bug found.
- Related: #233729 (closed, fixed by #236587) was the same class of missing `setResultRanges` call in `arith.constant`; #255123 (open) is a separate scalable `vector.step` bug in `StepCompareFolder` under `--canonicalize`.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`StepOp::inferResultRanges` returns early for scalable vectors without calling `setResultRanges`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/IR/VectorOps.cpp#L8696-L8711

Because the result's `IntegerValueRange` lattice remains uninitialized, `IntegerValueRange::join` treats it as the bottom/identity element at the `scf.if` region join. The `then` branch value (`%e`) vanishes from the joined range, leaving only the `else` branch constant `[5, 5]`, which `--int-range-optimizations` then materializes in place of the `scf.if`.

**Possible fix direction (not tried):**

In the `resultType.isScalable()` branch, set the maximal range for the storage bitwidth (for example, `ConstantIntRanges::maxRange(bitwidth)`) via `setResultRanges(getResult(), ...)` before returning.

</details>
