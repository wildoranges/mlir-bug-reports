> Draft, not filed. I do not plan to file it unless someone asks.

# [fuzzer-found][mlir][tensor] tensor.concat verifier adds the static sizes along the concatenation dim without an overflow check: it accepts a wrong result size, or asserts

## LLVM version and environment

- Commit: `f4f536f5fc51d874a6815f5817f2976296295aaa` (2026-12-20)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

**About the input:** the sizes are only written in the tensor types (nothing is allocated), and they are unrealistically
large: each operand has 2^62 elements. No pass is run; the problem is in the verifier while parsing.

`accepted.mlir` (2^62 + 2^62 concatenated into a static size of 7):
```mlir
func.func @static(%a: tensor<4611686018427387904xi1>, %b: tensor<4611686018427387904xi1>) -> tensor<7xi1> {
  %0 = tensor.concat dim(0) %a, %b : (tensor<4611686018427387904xi1>, tensor<4611686018427387904xi1>) -> tensor<7xi1>
  return %0 : tensor<7xi1>
}
```

`asserts.mlir` (2^62 + (2^62 + 1)):
```mlir
func.func @above(%a: tensor<4611686018427387904xi1>, %b: tensor<4611686018427387905xi1>) -> tensor<7xi1> {
  %0 = tensor.concat dim(0) %a, %b : (tensor<4611686018427387904xi1>, tensor<4611686018427387905xi1>) -> tensor<7xi1>
  return %0 : tensor<7xi1>
}
```

`asserts-dynamic-result.mlir` is `asserts.mlir` with the result type `tensor<?xi1>`, so the op itself looks valid:
```mlir
func.func @above_dyn(%a: tensor<4611686018427387904xi1>, %b: tensor<4611686018427387905xi1>) -> tensor<?xi1> {
  %0 = tensor.concat dim(0) %a, %b : (tensor<4611686018427387904xi1>, tensor<4611686018427387905xi1>) -> tensor<?xi1>
  return %0 : tensor<?xi1>
}
```

Commands:
```console
$ mlir-opt accepted.mlir -o /dev/null && echo verifies
$ mlir-opt asserts.mlir
$ mlir-opt asserts-dynamic-result.mlir
```

I ran these commands on the commit above.

## Expected behaviour

The verifier should reject `accepted.mlir` (the result size does not match the sum of the operand sizes) and report
an error for the other two (the sum does not fit in `int64_t`), instead of accepting the first and aborting on the
others. For comparison, sizes 4 and 4 concatenated into `tensor<7xi1>` are rejected:

```console
$ mlir-opt small.mlir
small.mlir:2:8: error: 'tensor.concat' op result type 'tensor<7xi1>'does not match inferred shape 'tensor<8xi1>' static sizes
```

## Actual behaviour

```console
$ mlir-opt accepted.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt asserts.mlir
<unknown>:0: error: invalid tensor dimension size
mlir-opt: .../mlir/include/mlir/IR/StorageUniquerSupport.h:180: static ConcreteT mlir::detail::StorageUserBase<mlir::RankedTensorType, mlir::TensorType, mlir::detail::RankedTensorTypeStorage, mlir::detail::TypeUniquer, mlir::ShapedType::Trait, mlir::ValueSemantics>::get(MLIRContext *, Args &&...) [ConcreteT = mlir::RankedTensorType, BaseT = mlir::TensorType, StorageT = mlir::detail::RankedTensorTypeStorage, UniquerT = mlir::detail::TypeUniquer, Traits = <mlir::ShapedType::Trait, mlir::ValueSemantics>, Args = <llvm::ArrayRef<long> &, mlir::Type &, mlir::Attribute &>]: Assertion `succeeded( ConcreteT::verifyInvariants(getDefaultDiagnosticEmitFn(ctx), args...))' failed.
...
#12 ... mlir::tensor::ConcatOp::verify() TensorOps.cpp:660:7
...
#16 ... mlir::RegisteredOperationName::Model<mlir::tensor::ConcatOp>::verifyInvariants(mlir::Operation*) OperationSupport.h:633:14
...
#19 ... (anonymous namespace)::OperationVerifier::verifyOnEntrance(mlir::Operation&) Verifier.cpp:315:25
$ mlir-opt asserts-dynamic-result.mlir
<unknown>:0: error: invalid tensor dimension size
mlir-opt: .../mlir/include/mlir/IR/StorageUniquerSupport.h:180: static ConcreteT mlir::detail::StorageUserBase<mlir::RankedTensorType, mlir::TensorType, mlir::detail::RankedTensorTypeStorage, mlir::detail::TypeUniquer, mlir::ShapedType::Trait, mlir::ValueSemantics>::get(MLIRContext *, Args &&...) [ConcreteT = mlir::RankedTensorType, BaseT = mlir::TensorType, StorageT = mlir::detail::RankedTensorTypeStorage, UniquerT = mlir::detail::TypeUniquer, Traits = <mlir::ShapedType::Trait, mlir::ValueSemantics>, Args = <llvm::ArrayRef<long> &, mlir::Type &, mlir::Attribute &>]: Assertion `succeeded( ConcreteT::verifyInvariants(getDefaultDiagnosticEmitFn(ctx), args...))' failed.
...
#12 ... mlir::tensor::ConcatOp::verify() TensorOps.cpp:660:7
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: Searched open and closed `llvm/llvm-project` issues and PRs for `tensor.concat overflow`, `tensor.concat verifier`, `ConcatOp verify overflow`, `SaturatedInteger`, `SaturatedInteger overflow`, `"invalid tensor dimension size"`, `tensor.concat inferResultType` and `concat dimension sum overflow` on 2026-12-20; no duplicate found.
- Related: #162776 (closed, an overflow in `tensor.concat` bufferization), #236718 (open, unchecked size product in `CollapseShapeOp::inferCollapsedType` during canonicalization), and PR #222117 (`tensor.expand_shape`/`collapse_shape` verifier now reports `number of elements exceeds the int64 range`).

## AI Declaration

This testcase was generated by an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`ConcatOp::verify` sums the sizes along `dim` with `SaturatedInteger`, then builds the inferred type from the sum:

https://github.com/llvm/llvm-project/blob/f4f536f5fc51d874a6815f5817f2976296295aaa/mlir/lib/Dialect/Tensor/IR/TensorOps.cpp#L654-L670

When both operands are static, `SaturatedInteger::operator+` is a plain `int64_t` addition (signed overflow; it wraps
in this build):

https://github.com/llvm/llvm-project/blob/f4f536f5fc51d874a6815f5817f2976296295aaa/mlir/include/mlir/Dialect/Utils/StaticValueUtils.h#L263-L267

- 2^62 + 2^62 wraps to `INT64_MIN`, which is `ShapedType::kDynamic`. The inferred size is then "dynamic", and the
  comparison loop skips dynamic sizes, so any static result size is accepted.
- 2^62 + (2^62 + 1) wraps to another negative value; `RankedTensorType::get` then fails its invariant check
  (`invalid tensor dimension size`) and asserts at `TensorOps.cpp:660`. This does not depend on the result type.

`ConcatOp::inferResultType` (used by the `InferConcatResultType` canonicalization) has the same sum:

https://github.com/llvm/llvm-project/blob/f4f536f5fc51d874a6815f5817f2976296295aaa/mlir/lib/Dialect/Tensor/IR/TensorOps.cpp#L598-L603

**Possible fix direction (hypothesis):**

Check the sum for overflow (for example with `llvm::AddOverflow`) and emit an error when it does not fit, like the
`number of elements exceeds the int64 range` diagnostic that PR #222117 added for the reshape verifiers.
`SaturatedInteger::operator*` has the same unchecked arithmetic; I did not test it.

</details>
