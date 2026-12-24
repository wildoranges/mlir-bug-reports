> **Draft note (delete before filing).** F324, mid priority. Not filed. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: the default `--tosa-to-linalg-pipeline` and `iree-compile` abort on unmodified upstream test functions. But quantized types are not meant to be lowered here, so a fix only turns the crash into an error, and nothing was found that sends such types to this pass. That is why high-priority condition 1 is not met.
> Same pass as [F261](tosa-conv-pool-lowering-unranked.md) (unranked tensors); the cause and the check are different. `tosa.conv3d` uses the template of `tosa.conv2d`, and `tosa.matmul` has no check either; both were only read, not run.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][tosa] tosa-to-linalg-named reaches llvm_unreachable for tosa.conv2d, tosa.depthwise_conv2d and tosa.matmul_t with quantized types

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`conv2d.mlir`:
```mlir
func.func @test_conv2d_quant_uniform(%arg0: tensor<1x4x4x4x!quant.uniform<i8:f32, 0.01>>, %arg1: tensor<8x1x1x4x!quant.uniform<i8:f32, 0.01>>, %arg2: tensor<8x!quant.uniform<i8:f32, 0.01>>) -> tensor<1x4x4x8x!quant.uniform<i32:f32, 0.01>> {
  %zp = "tosa.const" () <{ values = dense<0> : tensor<1xi8> }> : () -> tensor<1xi8>
  %0 = tosa.conv2d %arg0, %arg1, %arg2, %zp, %zp pad([0, 0, 0, 0]) stride([1, 1]) dilation([1, 1]) acc_type(i32) local_bound(true) : (tensor<1x4x4x4x!quant.uniform<i8:f32, 0.01>>, tensor<8x1x1x4x!quant.uniform<i8:f32, 0.01>>, tensor<8x!quant.uniform<i8:f32, 0.01>>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x4x4x8x!quant.uniform<i32:f32, 0.01>>
  return %0 : tensor<1x4x4x8x!quant.uniform<i32:f32, 0.01>>
}
```

`depthwise.mlir`:
```mlir
func.func @depthwise_conv2d_quant_type(%arg0: tensor<4x10x10x2x!quant.uniform<i8:f32, 0.015684768557548523>>, %arg1: tensor<1x1x2x3x!quant.uniform<i8<-127:127>:f32, 0.015680249780416489>>, %arg2: tensor<6xi32>) -> tensor<4x10x10x6x!quant.uniform<i32:f32, 0.078431375324726104>> {
  %0 = "tosa.const"() <{values = dense<7> : tensor<1xi8>}> : () -> tensor<1xi8>
  %1 = "tosa.const"() <{values = dense<11> : tensor<1xi8>}> : () -> tensor<1xi8>
  %2 = tosa.depthwise_conv2d %arg0, %arg1, %arg2, %0, %1 pad([0, 0, 0, 0]) stride([1, 1]) dilation([1, 1]) acc_type(i32) : (tensor<4x10x10x2x!quant.uniform<i8:f32, 0.015684768557548523>>, tensor<1x1x2x3x!quant.uniform<i8<-127:127>:f32, 0.015680249780416489>>, tensor<6xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<4x10x10x6x!quant.uniform<i32:f32, 0.078431375324726104>>
  return %2 : tensor<4x10x10x6x!quant.uniform<i32:f32, 0.078431375324726104>>
}
```

`matmul-t.mlir`:
```mlir
func.func @test_matmul_t_quantized_i8(%arg0: tensor<2x14x19x!quant.uniform<i8:f32, 0.125>>, %arg1: tensor<2x28x19x!quant.uniform<i8:f32, 0.25>>) -> tensor<2x14x28xi32> {
%azp0 = "tosa.const"() <{values = dense<0> : tensor<1xi8>}> : () -> tensor<1xi8>
%bzp0 = "tosa.const"() <{values = dense<0> : tensor<1xi8>}> : () -> tensor<1xi8>
%0 = tosa.matmul_t %arg0, %arg1, %azp0, %bzp0 : (tensor<2x14x19x!quant.uniform<i8:f32, 0.125>>, tensor<2x28x19x!quant.uniform<i8:f32, 0.25>>, tensor<1xi8>, tensor<1xi8>)  -> tensor<2x14x28xi32>
  return %0 : tensor<2x14x28xi32>
}
```

Commands:
```console
$ mlir-opt conv2d.mlir --pass-pipeline='builtin.module(func.func(tosa-to-linalg-named))'
$ mlir-opt depthwise.mlir --pass-pipeline='builtin.module(func.func(tosa-to-linalg-named))'
$ mlir-opt matmul-t.mlir --pass-pipeline='builtin.module(func.func(tosa-to-linalg-named))'
$ mlir-opt conv2d.mlir --tosa-to-linalg-pipeline
```

The functions are `@test_conv2d_quant_uniform` and `@test_matmul_t_quantized_i8` of `mlir/test/Dialect/Tosa/ops.mlir` and `@depthwise_conv2d_quant_type` of `tosa-decompose-depthwise.mlir`, unmodified. Those tests do not run this pass. I ran the commands on the commit above.

## Expected behaviour

The pass reports that it cannot lower the op, as it does for `tosa.avg_pool2d` with a quantized type: "failed to legalize operation". I do not expect it to support quantized types.

## Actual behaviour

All four commands abort:

```
unsupported non numeric type
UNREACHABLE executed at mlir/lib/Dialect/Linalg/IR/LinalgOps.cpp:566!
```

With `i8` and `i32` in place of the quantized types, the first three commands succeed. `--tosa-validate` rejects these types, but the default pipeline runs it after this pass.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `unsupported non numeric type`, `tosa-to-linalg-named quant.uniform`, `tosa conv2d quantized type crash linalg` on 2026-12-23; no report of this bug found.
- #62367 (closed 2023-05-26) was the same bug for `tosa.avg_pool2d`. A reply there says "I think the pass should not match if it encounters unsupported type instead of crashing", and it was fixed that way.
- PR #181616 (merged 2026-02-18) turned the same `llvm_unreachable` into an error for linalg ops that are parsed. Ops built inside a pass do not take that path.
- #255734 (open, filed 2026-12-23 by someone else) is the same crash of `tosa.matmul_t` with `!tosa.block_scaled` types. A fix that rejects only those types leaves this bug.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The three patterns create the linalg op without looking at the element type:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/TosaToLinalg/TosaToLinalgNamed.cpp#L608-L626

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/TosaToLinalg/TosaToLinalgNamed.cpp#L763-L770

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/TosaToLinalg/TosaToLinalgNamed.cpp#L1009-L1019

The builder of the body then finds a type that is neither complex, float nor integer:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Linalg/IR/LinalgOps.cpp#L551-L567

Without assertions this is undefined behaviour. The release build of IREE (`iree-compile`, 3.16.0rc20261223) crashes with a segmentation fault on all three files.

**Possible fix direction:**

Return `notifyMatchFailure` if the element type of the input is neither an integer nor a float. As a local experiment I did that in the three patterns. The commands then fail with "failed to legalize operation", and the upstream tests in `Dialect/{Arith,Linalg,LLVMIR,MemRef,OpenACC,SPIRV,Tensor,Tosa,Vector}`, `Conversion` and `Target` give the same results as before.

</details>
