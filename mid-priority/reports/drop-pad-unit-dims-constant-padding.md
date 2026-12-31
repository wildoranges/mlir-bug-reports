> **Draft note (delete before filing).** F230, mid priority. Not filed. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: valid IR, an unmodified upstream test among it, and a pass that real pipelines run (IREE's fold-unit-extent-dims passes fail in the same way on their own, per the first finding). Against it: `--canonicalize` in front avoids it, no pipeline of upstream has this pass, and a full `iree-compile` of the two small programs succeeds, because it canonicalizes first. No producer found.
> Brought up to date on 2026-12-25: the upstream test is new, and all commands were run again on `d2441c0cada6`. To be filed alone, not as part of a batch of mid-priority bugs.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][linalg] linalg-fold-unit-extent-dims: DropPadUnitDims folds constant padding given as SSA values but keeps the dynamic result type (assertion or invalid IR)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

**1. An upstream test, unchanged.** The `RUN` line of `mlir/test/Integration/Dialect/Linalg/CPU/test-padtensor.mlir` does not run this pass:

```console
$ mlir-opt mlir/test/Integration/Dialect/Linalg/CPU/test-padtensor.mlir --pass-pipeline='builtin.module(linalg-fold-unit-extent-dims)'
```

**2. Two small inputs.** `unit.mlir` (the unit dimension is padded by a constant 0 given as a value):
```mlir
func.func @f(%s: tensor<1x4xf32>) -> tensor<?x6xf32> {
  %z = arith.constant 0.0 : f32
  %c0 = arith.constant 0 : index
  %0 = tensor.pad %s low[%c0, 1] high[%c0, 1] {
  ^bb0(%i: index, %j: index):
    tensor.yield %z : f32
  } : tensor<1x4xf32> to tensor<?x6xf32>
  return %0 : tensor<?x6xf32>
}
```

`dyn.mlir` (the failure of the upstream test, reduced):
```mlir
func.func @f(%s: tensor<1x4xf32>) -> tensor<?x?xf32> {
  %z = arith.constant 0.0 : f32
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %0 = tensor.pad %s low[%c0, %c1] high[%c0, %c1] {
  ^bb0(%i: index, %j: index):
    tensor.yield %z : f32
  } : tensor<1x4xf32> to tensor<?x?xf32>
  return %0 : tensor<?x?xf32>
}
```

I ran the commands shown here and below on the commit above.

## Expected behaviour

The pass should drop the unit dimension and produce valid IR. Its own tests already use `%c0` and `%c1` as padding (`drop-unit-extent-dims.mlir`), but only with static result types.

## Actual behaviour

The upstream test:

```
test-padtensor.mlir:20:10: error: specified type 'tensor<?x?xf32>' does not match the inferred type 'tensor<?x5xf32>'
  %out = tensor.pad %dynamic low[%c0, %offset, %c0] high[%c0, %c0, %offset]  {
         ^
```

The small inputs:

```console
$ mlir-opt unit.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt unit.mlir --pass-pipeline='builtin.module(linalg-fold-unit-extent-dims)'
mlir-opt: .../llvm/include/llvm/Support/Casting.h:561: decltype(auto) llvm::cast(const From &) [To = mlir::Value, From = mlir::OpFoldResult]: Assertion `isa<To>(Val) && "cast<Ty>() argument of incompatible type!"' failed.
...
#26 ... mlir::linalg::ControlDropUnitDims::expandValue(mlir::RewriterBase&, mlir::Location, mlir::Value, mlir::Value, llvm::ArrayRef<llvm::SmallVector<long, 2u> >, mlir::linalg::ControlDropUnitDims const&) DropUnitDims.cpp:275:8
#27 ... (anonymous namespace)::DropPadUnitDims::matchAndRewrite(mlir::tensor::PadOp, mlir::PatternRewriter&) const DropUnitDims.cpp:733:9
$ mlir-opt dyn.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt dyn.mlir --pass-pipeline='builtin.module(linalg-fold-unit-extent-dims)'
dyn.mlir:5:8: error: specified type 'tensor<?xf32>' does not match the inferred type 'tensor<6xf32>'
```

With `use-rank-reducing-slices`, `unit.mlir` gives invalid IR instead: a `func.return` of `tensor<1x6xf32>` in a function that returns `tensor<?x6xf32>`. `--canonicalize` before the pass avoids all of these failures, because it moves the constants into the types; the pass does not say that it needs this. With the static result type `tensor<1x6xf32>` the pass succeeds without it.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `DropPadUnitDims`, `fold-unit-extent-dims tensor.pad`, `inferExpandShapeOutputShape`, `DropUnitDims pad dynamic`, `collapseValue expandValue DropUnitDims assertion` on 2026-12-22 and again on 2026-12-25; no report of this bug found.
- PR #150706 passes the declared result type to the new `tensor.pad`, which had inferred it before; the failure of the upstream test and of `dyn.mlir` comes from there (from reading the change, not run on an older version).
- Related, different causes: PR #192424 (open; a padding value defined inside the pad region), #239278 (open; the same assertion from `tosa-to-linalg` reductions).

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducers, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`isStaticZero` uses `getConstantIntValue`, which looks through `arith.constant`, but the new result type copies the declared, possibly dynamic, sizes:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Linalg/Transforms/DropUnitDims.cpp#L651-L673

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Linalg/Transforms/DropUnitDims.cpp#L707-L712

**Possible fix direction (hypothesis):**

Infer the type of the new `tensor.pad` from the folded padding and cast back to the declared type at the end.

</details>
