> Draft, not filed. I do not plan to file it unless someone asks.

# [fuzzer-found][mlir][tosa] tosa-to-linalg asserts on tosa.gather with unranked indices (GatherConverter checks the rank of values and result, not indices)

## LLVM version and environment

- Commit: `f4f536f5fc51d874a6815f5817f2976296295aaa` (2026-12-20)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`repro.mlir` is the upstream test `@test_gather_unranked_indices` from `mlir/test/Dialect/Tosa/ops.mlir`, unchanged:
```mlir
func.func @test_gather_unranked_indices(%arg0: tensor<13x21x3xf32>, %arg1: tensor<*xi32>) -> tensor<13x26x3xf32> {
  %0 = tosa.gather %arg0, %arg1 : (tensor<13x21x3xf32>, tensor<*xi32>) -> tensor<13x26x3xf32>
  return %0 : tensor<13x26x3xf32>
}
```

Commands:
```console
$ mlir-opt repro.mlir -o /dev/null && echo verifies
$ mlir-opt repro.mlir --pass-pipeline='builtin.module(func.func(tosa-to-linalg))'
$ mlir-opt repro.mlir --tosa-to-linalg-pipeline=validation=false
```

The input is valid: `tosa.gather` accepts unranked `indices` since PR #140618, and `tosa::GatherOp::verify` only checks
`indices` when it has a rank. `--tosa-validate` rejects unranked tensors (`failed level check: unranked tensor`), so the
default `--tosa-to-linalg-pipeline` stops before the conversion; the crash needs the conversion pass on its own or the
pipeline with `validation=false`. I ran these commands on the commit above.

## Expected behaviour

The pattern should fail to match, so that the conversion reports `failed to legalize operation 'tosa.gather'`, as it
already does when `values` or the result is unranked (see `@unranked_gather` in
`mlir/test/Conversion/TosaToLinalg/tosa-to-linalg-invalid.mlir`).

## Actual behaviour

```console
$ mlir-opt repro.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt repro.mlir '--pass-pipeline=builtin.module(func.func(tosa-to-linalg))'
mlir-opt: .../llvm/include/llvm/Support/Casting.h:561: decltype(auto) llvm::cast(const From &) [To = mlir::RankedTensorType, From = mlir::Type]: Assertion `isa<To>(Val) && "cast<Ty>() argument of incompatible type!"' failed.
...
#13 ... mlir::tensor::getMixedSize(mlir::OpBuilder&, mlir::Location, mlir::Value, long) TensorOps.cpp:87:20
...
#15 ... (anonymous namespace)::GatherConverter::inferDynamicDimsForGather(mlir::OpBuilder&, mlir::Location, mlir::Value, mlir::Value)::'lambda'(mlir::Value, long)::operator()(mlir::Value, long) const TosaToLinalg.cpp:2992:27
#16 ... (anonymous namespace)::GatherConverter::inferDynamicDimsForGather(mlir::OpBuilder&, mlir::Location, mlir::Value, mlir::Value) TosaToLinalg.cpp:2997:5
#17 ... (anonymous namespace)::GatherConverter::matchAndRewrite(mlir::tosa::GatherOp, mlir::tosa::GatherOpAdaptor, mlir::ConversionPatternRewriter&) const TosaToLinalg.cpp:2948:24
...
#39 ... (anonymous namespace)::TosaToLinalg::runOnOperation() TosaToLinalgPass.cpp:76:16
$ mlir-opt repro.mlir --tosa-to-linalg-pipeline=validation=false
mlir-opt: .../llvm/include/llvm/Support/Casting.h:561: decltype(auto) llvm::cast(const From &) [To = mlir::RankedTensorType, From = mlir::Type]: Assertion `isa<To>(Val) && "cast<Ty>() argument of incompatible type!"' failed.
...
#17 ... (anonymous namespace)::GatherConverter::matchAndRewrite(mlir::tosa::GatherOp, mlir::tosa::GatherOpAdaptor, mlir::ConversionPatternRewriter&) const TosaToLinalg.cpp:2948:24
```

For comparison, the same conversion with an unranked `values` operand and ranked `indices` (`values.mlir`) fails cleanly:

```console
$ mlir-opt values.mlir '--pass-pipeline=builtin.module(func.func(tosa-to-linalg))'
values.mlir:2:8: error: failed to legalize operation 'tosa.gather': %0 = "tosa.gather"(%arg0, %arg1) : (tensor<*xf32>, tensor<13x26xi32>) -> tensor<13x26x3xf32>
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: Searched open and closed `llvm/llvm-project` issues and PRs for `GatherConverter`, `inferDynamicDimsForGather`, `tosa.gather unranked`, `tosa gather unranked indices`, `test_gather_unranked_indices`, `"unranked tensors not supported" gather` and `tosa-to-linalg unranked crash` on 2026-12-20; no report about unranked `indices`.
- Same class: #131087 (fixed by PR #131805, which added the rank checks for `values` and the result), #243213 (open, `tosa.transpose`), #243214 (closed, `tosa.rescale`), #243225 (open, `--tosa-to-tensor`), and #177966 / PR #178188 (scatter in `--tosa-to-scf`). #254412 is a different bug in the same helper (dynamic sizes taken from the operands).

## AI Declaration

This testcase was generated by an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`GatherConverter::matchAndRewrite` returns `notifyMatchFailure("unranked tensors not supported")` when `values` or the
result is unranked, but does not look at `indices`:

https://github.com/llvm/llvm-project/blob/f4f536f5fc51d874a6815f5817f2976296295aaa/mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp#L2943-L2949

`inferDynamicDimsForGather` then asks for dimension 1 of `indices` through `tensor::getMixedSize`, which casts its
operand type to `RankedTensorType`:

https://github.com/llvm/llvm-project/blob/f4f536f5fc51d874a6815f5817f2976296295aaa/mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp#L2984-L3000

**Possible fix direction (hypothesis):**

Include `indices` in the rank check, as `RowGatherConverter` in the same file already does for all of its operands:

https://github.com/llvm/llvm-project/blob/f4f536f5fc51d874a6815f5817f2976296295aaa/mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp#L3009-L3015

</details>
