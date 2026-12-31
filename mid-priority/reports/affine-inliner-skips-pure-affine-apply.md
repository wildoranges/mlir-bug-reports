> **Draft note (delete before filing).** Draft, not filed. F010, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `--inline` produces invalid IR when inlining a callee with `affine.apply` into an `affine.for` without canonicalization (or produces an unparseable non-affine `affine_map` even with default `--inline` for a semi-affine map). The input is similar to upstream `mlir/test/Dialect/Affine/inlining.mlir`, but no frontend producer was found.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][Affine] AffineInlinerInterface skips pure affine.apply and emits invalid IR when inlining into affine.for

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`inline-apply.mlir`:
```mlir
func.func @callee(%n: index) -> index {
  %r = affine.apply affine_map<()[s0] -> (s0 * 2)>()[%n]
  return %r : index
}

func.func @caller(%A: memref<20xi32>) {
  %c7 = arith.constant 7 : i32
  affine.for %i = 0 to 10 {
    %x = func.call @callee(%i) : (index) -> index
    memref.store %c7, %A[%x] : memref<20xi32>
  }
  return
}
```

Command:
```console
$ mlir-opt inline-apply.mlir -o /dev/null
$ mlir-opt inline-apply.mlir --inline='default-pipeline=cse'
```

Note that `--inline` with its default pipeline (`canonicalize`) produces valid output for `inline-apply.mlir` because post-inlining canonicalization promotes `s0` to a dimension operand (`affine_map<(d0) -> (d0 * 2)>`). Any inliner pipeline without canonicalization (such as `--inline='default-pipeline=cse'` or `--inline="default-pipeline=''"`) fails verification immediately.

Furthermore, with a valid semi-affine map (`inline-apply-semiaffine.mlir`), even the default `--inline` produces an invalid `affine_map` that fails to re-parse:
```mlir
func.func @callee(%n: index) -> index {
  %r = affine.apply affine_map<()[s0] -> (s0 * s0)>()[%n]
  return %r : index
}

func.func @caller(%A: memref<100xi32>) {
  %c7 = arith.constant 7 : i32
  affine.for %i = 0 to 10 {
    %x = func.call @callee(%i) : (index) -> index
    memref.store %c7, %A[%x] : memref<100xi32>
  }
  return
}
```

Command:
```console
$ mlir-opt inline-apply-semiaffine.mlir --inline > inlined.mlir
$ mlir-opt inlined.mlir -o /dev/null
```

This pattern is similar to `mlir/test/Dialect/Affine/inlining.mlir` (calling a function containing affine operations from inside an `affine.for`); no frontend producer was found that generates this specific call pattern.

## Expected behaviour

`AffineInlinerInterface::isLegalToInline` rejects inlining `@callee(%i)` into `affine.for` whenever substituting the loop induction variable `%i` (an affine dimension) for `%n` violates affine symbol rules, or keeps the IR valid after inlining regardless of the inliner's post-inlining pipeline.

## Actual behaviour

`inline-apply.mlir` verifies on its own (exit 0), but `--inline='default-pipeline=cse'` (and `--inline="default-pipeline=''"`) fails verification:

```
inline-apply.mlir:2:8: error: dimensional operand cannot be used as a symbol
  %r = affine.apply affine_map<()[s0] -> (s0 * 2)>()[%n]
       ^
inline-apply.mlir:9:10: note: called from
    %x = func.call @callee(%i) : (index) -> index
         ^
inline-apply.mlir:2:8: note: see current operation: %1 = "affine.apply"(%arg1) <{map = affine_map<()[s0] -> (s0 * 2)>}> : (index) -> index
  %r = affine.apply affine_map<()[s0] -> (s0 * 2)>()[%n]
       ^
```

For `inline-apply-semiaffine.mlir`, default `--inline` succeeds but emits `#map1 = affine_map<(d0) -> (d0 * d0)>`, which fails to re-parse:

```
inlined.mlir:2:32: error: non-affine expression: at least one of the multiply operands has to be either a constant or symbolic
#map1 = affine_map<(d0) -> (d0 * d0)>
                               ^
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `"AffineInlinerInterface"`, `"remainsLegalAfterInline"`, `affine.apply inliner "dimensional operand"` on 2026-12-29; no report of this bug found. Open PR #124082 concerns inlining calls containing affine maps into `scf.for` rather than `AffineInlinerInterface` skipping pure `affine.apply`.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

In `AffineInlinerInterface::isLegalToInline(Region *dest, Region *src, ...)`, operations with no memory effects are skipped before the `llvm::TypeSwitch` that handles `AffineApplyOp`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Affine/IR/AffineOps.cpp#L177-L199

Because `affine.apply` is `Pure`, `iface.hasNoEffect()` is always true, so the `.Case<AffineApplyOp, ...>` branch is unreachable dead code. Inlining proceeds and substitutes the loop induction variable into a symbol operand position, violating `AffineApplyOp::verify`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Affine/IR/AffineOps.cpp#L592-L596

A secondary issue is visible by reading `remainsLegalAfterInline(AffineApplyOp, ...)` itself:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Affine/IR/AffineOps.cpp#L128-L141

Unlike the `AffineReadOpInterface`/`AffineWriteOpInterface` overload (`#L108-L120`), which checks dimension operands with `isValidDim` and symbol operands with `isValidSymbol` separately, the `AffineApplyOp` specialization checks `isValidDim(op.getResult(), src)` first and then checks all `op.getMapOperands()` with `isValidDim`. Because a function argument `%n` is a valid dimension in `src`, `isValidDim(op.getResult(), src)` is true (`#L603-L605`), so it would still allow mapping a symbol operand to a loop IV even if reached.

**Possible fix direction (not tried):**

Check `AffineApplyOp` before skipping `hasNoEffect()` operations in `AffineInlinerInterface::isLegalToInline`, and update `remainsLegalAfterInline(AffineApplyOp, ...)` to validate dimension operands with `isValidDim` and symbol operands with `isValidSymbol` separately (matching the `AffineReadOpInterface`/`AffineWriteOpInterface` overload).

</details>
