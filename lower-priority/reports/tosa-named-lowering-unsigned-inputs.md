> Draft, not filed. I do not plan to file it unless someone asks. F316.
> Lower because unsigned inputs are not supported here: `tosa-validate` rejects them, and the fix is probably only a clean error. No real program was found.
> `tosa.matmul` had the same bug. PR #251942 (merged 2026-12-16) made it a clean rejection, so this report is about the other three ops.

# [fuzzer-found][mlir][tosa] tosa-to-linalg-named creates invalid IR for tosa.depthwise_conv2d, tosa.matmul_t and tosa.avg_pool2d with unsigned inputs instead of rejecting them

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`depthwise.mlir`:
```mlir
func.func @depthwise_conv2d_as_mul_ui8(%arg0: tensor<4x10x10x2xui8>, %arg1: tensor<1x1x2x3xui8>, %arg2: tensor<6xi32>) -> tensor<4x10x10x6xi32> {
  %input_zp = "tosa.const"() <{values = dense<7> : tensor<1xui8>}> : () -> tensor<1xui8>
  %weight_zp = "tosa.const"() <{values = dense<11> : tensor<1xui8>}> : () -> tensor<1xui8>
  %0 = tosa.depthwise_conv2d %arg0, %arg1, %arg2, %input_zp, %weight_zp pad([0, 0, 0, 0]) stride([1, 1]) dilation([1, 1]) acc_type(i32) : (tensor<4x10x10x2xui8>, tensor<1x1x2x3xui8>, tensor<6xi32>, tensor<1xui8>, tensor<1xui8>) -> tensor<4x10x10x6xi32>
  return %0 : tensor<4x10x10x6xi32>
}
```

`matmul-t.mlir`:
```mlir
func.func @matmul_t_i8_zero_point(%arg0: tensor<2x5x3xui8>, %arg1: tensor<2x6x3xui8>) -> tensor<2x5x6xi32> {
  %a_zp = "tosa.const"() <{values = dense<0> : tensor<1xui8>}> : () -> tensor<1xui8>
  %b_zp = "tosa.const"() <{values = dense<0> : tensor<1xui8>}> : () -> tensor<1xui8>
  %0 = tosa.matmul_t %arg0, %arg1, %a_zp, %b_zp : (tensor<2x5x3xui8>, tensor<2x6x3xui8>, tensor<1xui8>, tensor<1xui8>) -> tensor<2x5x6xi32>
  return %0 : tensor<2x5x6xi32>
}
```

`avg-pool.mlir`:
```mlir
func.func @avg_pool_i8(%arg0: tensor<1x6x34x62xui8>) -> (tensor<1x5x33x62xui8>) {
  %input_zp = "tosa.const"() <{values = dense<0> : tensor<1xui8>}> : () -> tensor<1xui8>
  %output_zp = "tosa.const"() <{values = dense<0> : tensor<1xui8>}> : () -> tensor<1xui8>
  %0 = tosa.avg_pool2d %arg0, %input_zp, %output_zp kernel([4, 4]) stride([1, 1]) pad([1, 1, 1, 1]) acc_type(i32) : (tensor<1x6x34x62xui8>, tensor<1xui8>, tensor<1xui8>) -> tensor<1x5x33x62xui8>
  return %0 : tensor<1x5x33x62xui8>
}
```

Commands:
```console
$ mlir-opt depthwise.mlir --pass-pipeline='builtin.module(func.func(tosa-to-linalg-named))'
$ mlir-opt matmul-t.mlir --pass-pipeline='builtin.module(func.func(tosa-to-linalg-named))'
$ mlir-opt avg-pool.mlir --pass-pipeline='builtin.module(func.func(tosa-to-linalg-named))'
```

The first function is `@depthwise_conv2d_as_mul_ui8` of `mlir/test/Dialect/Tosa/tosa-decompose-depthwise.mlir`, unmodified. The other two are `@matmul_t_i8_zero_point` and `@avg_pool_i8` of `mlir/test/Conversion/TosaToLinalg/tosa-to-linalg-named.mlir` with `ui8` instead of `i8`. I ran the commands on the commit above.

## Expected behaviour

`failed to legalize operation`, as for `tosa.conv2d` and `tosa.matmul` with `ui8`.

## Actual behaviour

The first two commands give an `arith.extsi` on `ui8`, the third one a padding constant of type `ui8`:

```
<unknown>:0: error: 'arith.extsi' op operand #0 must be signless-fixed-width-integer-like, but got 'ui8'
<unknown>:0: error: 'arith.extsi' op operand #0 must be signless-fixed-width-integer-like, but got 'ui8'
avg-pool.mlir:4:8: error: 'arith.constant' op integer return type must be signless
```

The default `--tosa-to-linalg-pipeline` gives the same errors for the last two, because this pass runs before `tosa-validate`. After `--tosa-convert-integer-type-to-signless` all three are lowered.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `tosa-to-linalg-named unsigned`, `tosa depthwise_conv2d ui8`, `tosa avg_pool2d unsigned`, `tosa.matmul_t unsigned`, `"must be signless" tosa` on 2026-12-23; no report of this bug found.
- PR #251942 (merged) added this check for `tosa.matmul`. Its description says that the lowering "produced an invalid `arith.extsi`" for `ui8` zero points.
- PR #123290 (merged) added support for unsigned `tosa.max_pool2d` in the same pass.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool. The tool had also run the first input, but it did not report the failure. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`ConvConverter` rejects unsigned inputs:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/TosaToLinalg/TosaToLinalgNamed.cpp#L520-L522

`DepthwiseConvConverter`, `MatMulTConverter` and `AvgPool2dConverter` have no such check. They build linalg ops on `ui8` tensors, and the bodies of these ops, or the padding constant, use ops of `arith` that only accept signless integers.

**Possible fix direction:**

Add the check to the three patterns. As a local experiment I did that. The three commands then fail with "failed to legalize operation", the `i8` versions are still lowered, and the tests in `Dialect/{Affine,Arith,Func,GPU,Linalg,MemRef,SCF,SparseTensor,SPIRV,Tensor,Tosa,Vector,XeGPU}`, `Conversion` and `Transforms` give the same results as before.

</details>
