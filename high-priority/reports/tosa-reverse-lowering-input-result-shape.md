> **Draft note (delete before filing).** F189, high priority. Not filed. Per [#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15) of the campaign thread, a batch of high-priority bugs is signed off in the thread before it is filed. Same TOSA dynamic-dim class as F190 (#254412) and F206.

# [fuzzer-found][mlir][tosa] tosa-to-linalg: ReverseConverter builds its init tensor from the input type but its result from the result type (invalid linalg.generic; iree-compile fails on a valid program), and asserts on unranked inputs

## LLVM version and environment

- Commit: `9c9fd7bb3d833bb2d52531da7a324b8a7166ffac` (2026-12-19)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`repro.mlir` (input more dynamic than the result):
```mlir
func.func @reverse_dyn_to_static(%arg0: tensor<?x3xf32>) -> tensor<2x3xf32> {
  %0 = tosa.reverse %arg0 axis(0) : (tensor<?x3xf32>) -> tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}
```

`repro2.mlir` (result more dynamic than the input):
```mlir
func.func @reverse_static_to_dyn(%arg0: tensor<2x3xf32>) -> tensor<?x3xf32> {
  %0 = tosa.reverse %arg0 axis(0) : (tensor<2x3xf32>) -> tensor<?x3xf32>
  return %0 : tensor<?x3xf32>
}
```

`repro3.mlir` (unranked input):
```mlir
func.func @reverse_unranked(%arg0: tensor<*xf32>) -> tensor<2x3xf32> {
  %0 = tosa.reverse %arg0 axis(0) : (tensor<*xf32>) -> tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}
```

Commands:
```console
$ mlir-opt repro.mlir -o /dev/null && echo verifies
$ mlir-opt repro.mlir --pass-pipeline='builtin.module(func.func(tosa-to-linalg))'
$ mlir-opt repro.mlir --tosa-to-linalg-pipeline=validation=false
$ mlir-opt repro2.mlir --pass-pipeline='builtin.module(func.func(tosa-to-linalg))'
$ mlir-opt repro3.mlir --pass-pipeline='builtin.module(func.func(tosa-to-linalg))'
```

All three inputs verify. I ran these commands on the commit above.

**How such input arises (IREE end-to-end compilation failure).** A valid TOSA program where a constant tensor is relaxed with a `tensor.cast` to `tensor<?x3xf32>` (runtime size is still 2) passes IREE's own TOSA validation (IREE attaches a TOSA target with `extensions = {"dynamic", "doubleround"}` and `level = none` before `tosa-validate`) and then fails in `TosaToLinalg` during `iree-compile`:

```mlir
func.func @reverse_f32() {
  %0 = arith.constant dense<[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]> : tensor<2x3xf32>
  %c = tensor.cast %0 : tensor<2x3xf32> to tensor<?x3xf32>
  %1 = tosa.reverse %c axis(0) : (tensor<?x3xf32>) -> tensor<2x3xf32>
  check.expect_eq_const(%1, dense<[[4.0, 5.0, 6.0], [1.0, 2.0, 3.0]]> : tensor<2x3xf32>) : tensor<2x3xf32>
  return
}
```

```console
$ iree-compile --output-format=vm-bytecode --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=generic reverse.mlir -o rev.vmfb
reverse.mlir:4:8: error: 'linalg.generic' op expected type of operand #0 ('tensor<?x3xf32>') to match type of corresponding result ('tensor<2x3xf32>')
  %1 = tosa.reverse %c axis(0) : (tensor<?x3xf32>) -> tensor<2x3xf32>
       ^
```

This was run on 2026-12-19 with IREE `d7527a5cff72` (assertions on; bundled llvm-project `d894eac409` has the same `ReverseConverter` as the commit above). The same program without the `tensor.cast` compiles cleanly (`exit 0`). With `--mlir-print-ir-after-failure`, the failing pass is `TosaToLinalg` inside IREE's input conversion.

## Expected behaviour

`tosa-to-linalg` should produce a valid `linalg.generic` (with an init `tensor.empty` matching the *result* type and dynamic sizes only for dynamic result dimensions) or fail to match. It should not assert on unranked inputs.

## Actual behaviour

`ReverseConverter` creates `tensor.empty` with the *input* type but `linalg.generic` with the *result* type, failing verification in both ranked directions, and asserts on unranked inputs:

```console
$ mlir-opt repro.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt repro.mlir '--pass-pipeline=builtin.module(func.func(tosa-to-linalg))'
repro.mlir:2:8: error: 'linalg.generic' op expected type of operand #0 ('tensor<?x3xf32>') to match type of corresponding result ('tensor<2x3xf32>')
  %0 = tosa.reverse %arg0 axis(0) : (tensor<?x3xf32>) -> tensor<2x3xf32>
       ^
repro.mlir:2:8: note: see current operation:
%5 = "linalg.generic"(%4) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 0, 1>}> ({
^bb0(%arg1: f32):
  %6 = "linalg.index"() <{dim = 0 : i64}> : () -> index
  %7 = "arith.constant"() <{value = 1 : index}> : () -> index
  %8 = "arith.subi"(%3, %7) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
  %9 = "arith.subi"(%8, %6) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
  %10 = "linalg.index"() <{dim = 1 : i64}> : () -> index
  %11 = "tensor.extract"(%arg0, %9, %10) : (tensor<?x3xf32>, index, index) -> f32
$ mlir-opt repro.mlir --tosa-to-linalg-pipeline=validation=false
repro.mlir:2:8: error: 'linalg.generic' op expected type of operand #0 ('tensor<?x3xf32>') to match type of corresponding result ('tensor<2x3xf32>')
  %0 = tosa.reverse %arg0 axis(0) : (tensor<?x3xf32>) -> tensor<2x3xf32>
       ^
repro.mlir:2:8: note: see current operation:
%5 = "linalg.generic"(%4) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 0, 1>}> ({
^bb0(%arg1: f32):
  %6 = "linalg.index"() <{dim = 0 : i64}> : () -> index
  %7 = "arith.constant"() <{value = 1 : index}> : () -> index
  %8 = "arith.subi"(%3, %7) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
  %9 = "arith.subi"(%8, %6) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
  %10 = "linalg.index"() <{dim = 1 : i64}> : () -> index
  %11 = "tensor.extract"(%arg0, %9, %10) : (tensor<?x3xf32>, index, index) -> f32
$ mlir-opt repro2.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt repro2.mlir '--pass-pipeline=builtin.module(func.func(tosa-to-linalg))'
repro2.mlir:2:8: error: 'linalg.generic' op expected type of operand #0 ('tensor<2x3xf32>') to match type of corresponding result ('tensor<?x3xf32>')
  %0 = tosa.reverse %arg0 axis(0) : (tensor<2x3xf32>) -> tensor<?x3xf32>
       ^
repro2.mlir:2:8: note: see current operation:
%3 = "linalg.generic"(%2) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 0, 1>}> ({
^bb0(%arg1: f32):
  %4 = "linalg.index"() <{dim = 0 : i64}> : () -> index
  %5 = "arith.constant"() <{value = 1 : index}> : () -> index
  %6 = "arith.subi"(%1, %5) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
  %7 = "arith.subi"(%6, %4) <{overflowFlags = #arith.overflow<none>}> : (index, index) -> index
  %8 = "linalg.index"() <{dim = 1 : i64}> : () -> index
  %9 = "tensor.extract"(%arg0, %7, %8) : (tensor<2x3xf32>, index, index) -> f32
$ mlir-opt repro3.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt repro3.mlir '--pass-pipeline=builtin.module(func.func(tosa-to-linalg))'
mlir-opt: .../build/tools/mlir/include/mlir/IR/BuiltinTypeInterfaces.h.inc:632: int64_t mlir::ShapedType::getRank() const: Assertion `(*this).hasRank() && "cannot query rank of unranked shaped type"' failed.
...
#11 ... (anonymous namespace)::ReverseConverter::matchAndRewrite(mlir::tosa::ReverseOp, mlir::PatternRewriter&) const TosaToLinalg.cpp:0:0
#13 ... void llvm::function_ref<void ()>::callback_fn<mlir::PatternApplicator::matchAndRewrite(mlir::Operation*, mlir::PatternRewriter&, llvm::function_ref<bool (mli... STLFunctionalExtras.h:46:12
...
#30 ... (anonymous namespace)::TosaToLinalg::runOnOperation() TosaToLinalgPass.cpp:76:16
```

With TOSA 1.1 validation enabled (`--pass-pipeline='builtin.module(tosa-attach-target{specification_version=1.1.draft profiles=pro_fp extensions=dynamic}, tosa-validate, func.func(tosa-to-linalg))'`), `repro.mlir` passes `tosa-validate` and fails with the same `linalg.generic` verifier error in `tosa-to-linalg`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: Searched open and closed `llvm/llvm-project` issues and PRs for `ReverseConverter`, `tosa.reverse unranked`, `tosa-to-linalg reverse` and `"cannot query rank of unranked shaped type"` on 2026-12-19; nothing about `tosa.reverse`.
- Same class: dynamic dimensions taken from the input instead of the result (#254412 for `tosa.gather`, F206 for `tosa.avg_pool2d`/`tosa.resize`; PR #72724 and PR #73240 fixed `tosa.matmul` and `tosa.conv2d`); unranked inputs in other TOSA conversions (#243213, #243214, #243225; PR #131805 fixed reduce and gather, not reverse).

## AI Declaration

This testcase was generated by an automated MLIR testing tool that I am developing; some of its steps use AI. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`ReverseConverter` queries `inputTy.getRank()` without checking `hasRank()`, collects dynamic sizes from `inputTy`, creates the `tensor.empty` with `inputTy.getShape()`, and then builds the `linalg.generic` with `resultTy`:

https://github.com/llvm/llvm-project/blob/9c9fd7bb3d833bb2d52531da7a324b8a7166ffac/mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp#L2640-L2675

When `inputTy` and `resultTy` differ in dynamism (e.g. `tensor<?x3xf32>` vs `tensor<2x3xf32>`), the `linalg.generic` init operand type does not match its result type, which fails verification.

**Possible fix direction (hypothesis):**

Return a match failure when `inputTy` or `resultTy` is unranked (`!isa<RankedTensorType>(...)`), and create the `tensor.empty` with `resultTy.getShape()`, collecting `tensor::DimOp` values from `input` only for dimensions that are dynamic in `resultTy`.

</details>
