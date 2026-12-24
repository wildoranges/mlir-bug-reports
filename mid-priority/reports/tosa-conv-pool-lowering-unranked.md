> **Draft note (delete before filing).** F261, poolings and convolutions in one issue, mid priority. Not filed. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: an unmodified upstream test input crashes a registered pass, and the default TOSA pipeline crashes too. But unranked TOSA tensors are meant to go through shape inference first, no frontend was found that produces them, and `--tosa-validate` rejects them. Same class as #243213 (`tosa.transpose`, open) and #243214 (`tosa.rescale`, fixed).
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][tosa] tosa-to-linalg-named crashes on convolutions and poolings with unranked tensors

## LLVM version and environment

- Commit: `4c1d8c919dca9542fa703245445f8c8523a44d61` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`conv.mlir` is `@test_conv2d_unranked_input` from `mlir/test/Dialect/Tosa/ops.mlir`:
```mlir
func.func @test_conv2d_unranked_input(%arg0: tensor<*xf32>, %arg1: tensor<8x1x1x4xf32>, %arg2: tensor<8xf32>, %arg3: tensor<1xf32>, %arg4: tensor<1xf32>) -> tensor<1x4x4x8xf32> {
  %0 = tosa.conv2d %arg0, %arg1, %arg2, %arg3, %arg4 pad([0, 0, 0, 0]) stride([1, 1]) dilation([1, 1]) acc_type(f32) local_bound(true) : (tensor<*xf32>, tensor<8x1x1x4xf32>, tensor<8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x4x4x8xf32>
  return %0 : tensor<1x4x4x8xf32>
}
```

`avg.mlir`:
```mlir
func.func @avg_pool_unranked_input(%arg0: tensor<*xf32>) -> tensor<1x5x33x62xf32> {
  %input_zp = "tosa.const"() <{values = dense<0.0> : tensor<1xf32>}> : () -> tensor<1xf32>
  %output_zp = "tosa.const"() <{values = dense<0.0> : tensor<1xf32>}> : () -> tensor<1xf32>
  %0 = tosa.avg_pool2d %arg0, %input_zp, %output_zp kernel([4, 4]) stride([1, 1]) pad([1, 1, 1, 1]) acc_type(f32) : (tensor<*xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x5x33x62xf32>
  return %0 : tensor<1x5x33x62xf32>
}
```

`max.mlir`:
```mlir
func.func @max_pool_unranked_input(%arg0: tensor<*xf32>) -> tensor<1x4x32x62xf32> {
  %0 = tosa.max_pool2d %arg0 kernel([3, 3]) stride([1, 1]) pad([0, 0, 0, 0]) : (tensor<*xf32>) -> tensor<1x4x32x62xf32>
  return %0 : tensor<1x4x32x62xf32>
}
```

Commands:
```console
$ mlir-opt conv.mlir --tosa-to-linalg-pipeline
$ mlir-opt avg.mlir --tosa-to-linalg-pipeline
$ mlir-opt max.mlir --tosa-to-linalg-pipeline
```

All three inputs verify. They do not follow the comment next to the TOSA tensor type (`TosaTypesBase.td`), which asks for shape inference before the lowering, so this report is about the crash, not about a missing lowering.

I ran the commands shown here and below on the commit above.

## Expected behaviour

The conversion should fail with an error. The tests of this pass ask for it: "Unranked operands must fail conversion cleanly before accessing their shape" (`@matmul_unranked_a` in `mlir/test/Conversion/TosaToLinalg/tosa-to-linalg-named-invalid.mlir`).

## Actual behaviour

```console
$ mlir-opt conv.mlir --tosa-to-linalg-pipeline
mlir-opt: tools/mlir/include/mlir/IR/BuiltinTypeInterfaces.h.inc:632: int64_t mlir::ShapedType::getRank() const: Assertion `(*this).hasRank() && "cannot query rank of unranked shaped type"' failed.
...
 inferDynamicDimsForConv(...)
 ConvConverter<mlir::tosa::Conv2DOp, ...>::matchAndRewrite(...) const mlir/lib/Conversion/TosaToLinalg/TosaToLinalgNamed.cpp
$ mlir-opt avg.mlir --tosa-to-linalg-pipeline
mlir-opt: llvm/include/llvm/ADT/ArrayRef.h:195: ArrayRef<T> llvm::ArrayRef<long>::drop_front(size_t) const [T = long]: Assertion `size() >= N && "Dropping more elements than exist"' failed.
...
 mlir::tosa::checkHasDynamicBatchDims<mlir::tosa::AvgPool2dOp>(...) mlir/include/mlir/Dialect/Tosa/Utils/ConversionUtils.h
 (anonymous namespace)::AvgPool2dConverter::matchAndRewrite(...) const mlir/lib/Conversion/TosaToLinalg/TosaToLinalgNamed.cpp
$ mlir-opt max.mlir --tosa-to-linalg-pipeline
<unknown>:0: warning: could not cast operand of type 'tensor<*xf32>' to 'f32'
unsupported non numeric type
UNREACHABLE executed at mlir/lib/Dialect/Linalg/IR/LinalgOps.cpp:566!
...
 (anonymous namespace)::MaxPool2dConverter::matchAndRewrite(...) const mlir/lib/Conversion/TosaToLinalg/TosaToLinalgNamed.cpp
```

`tosa-to-linalg-named` on its own asserts in the same way as `conv.mlir` for an unranked input of `tosa.conv3d` or `tosa.depthwise_conv2d`, and for an unranked result of `tosa.conv2d`. In the default pipeline, `tosa.depthwise_conv2d` already asserts in `--tosa-optional-decompositions` (`TosaDecomposeDepthwise.cpp`). `@test_avg_pool2d_unranked_input` from `tosa-infer-shapes.mlir` gives the assertion of `avg.mlir`.

`--tosa-validate` rejects these programs (`failed level check: unranked tensor`), but the pipeline runs it after `tosa-to-linalg-named`, and `tosa-infer-shapes` cannot infer the rank of a function argument.

`tosa.resize` with an unranked input asserts in the same way when `tosa-to-linalg` is run on its own (`cast<RankedTensorType>` in `ResizeUnaryConverter`). In the default pipeline it is rejected by the validation first.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `tosa.conv2d unranked`, `inferDynamicDimsForConv`, `avg_pool2d unranked`, `tosa max_pool2d unranked`, `checkHasDynamicBatchDims`, `AvgPool2dConverter`, `tosa unranked crash`, `tosa-to-linalg-named unranked`, `tosa resize unranked` on 2026-12-22; no report of this bug found.
- Same class, other ops: #243213 (`tosa.transpose`, open), #243225 (`--tosa-to-tensor`, open), #243214 (`tosa.rescale`, fixed by PR #251977). PR #134856 allowed unranked inputs and weights for the convolutions; its description leaves the check to the validation pass, which the default pipeline runs later. PR #177999 guarded the shape inference of the pooling ops against unranked inputs, but not this lowering.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The convolution patterns ask for the rank of the input without checking that there is one:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Conversion/TosaToLinalg/TosaToLinalgNamed.cpp#L328-L329

`AvgPool2dConverter` calls `checkHasDynamicBatchDims` without checking the rank. The helper drops the first dimension of every type that has no static shape, and an unranked type has an empty shape:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/include/mlir/Dialect/Tosa/Utils/ConversionUtils.h#L77-L81

`MaxPool2dConverter` builds `linalg.pooling_nhwc_max` from the unranked input:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Conversion/TosaToLinalg/TosaToLinalgNamed.cpp#L1189-L1192

**Possible fix direction (hypothesis):**

Check that the input and the result are ranked at the start of these patterns, as the `tosa.matmul` pattern in the same file and PR #251977 (`tosa.rescale`) do.

</details>
