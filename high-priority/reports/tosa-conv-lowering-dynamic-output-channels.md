# [fuzzer-found][mlir][tosa] tosa-to-linalg-named takes a dynamic number of output channels from the input of the convolution (invalid IR for tosa.depthwise_conv2d, wrong values for tosa.conv2d; iree-compile fails on a valid program)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux
- IREE runs: `d7527a5cff72` (assertions on); its bundled llvm-project (`d894eac409`) has the same code for the functions named below

## Reproducer

**1. `tosa.depthwise_conv2d`, invalid IR.** `depthwise.mlir` is `@depthwise_conv` of `mlir/test/Conversion/TosaToLinalg/tosa-to-linalg-named.mlir`; I only changed the 33 channels of the result to `?` and returned the result:
```mlir
func.func @depthwise_conv(%arg0 : tensor<1x7x5x3xf32>, %arg1 : tensor<3x1x3x11xf32>, %arg2 : tensor<33xf32>) -> tensor<1x5x5x?xf32> {
  %input_zp = "tosa.const"() <{values = dense<0.0> : tensor<1xf32>}> : () -> tensor<1xf32>
  %weight_zp = "tosa.const"() <{values = dense<0.0> : tensor<1xf32>}> : () -> tensor<1xf32>
  %2 = tosa.depthwise_conv2d %arg0, %arg1, %arg2, %input_zp, %weight_zp pad([0, 0, 0, 0]) stride([1, 1]) dilation([1, 1]) acc_type(f32) : (tensor<1x7x5x3xf32>, tensor<3x1x3x11xf32>, tensor<33xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x5x5x?xf32>
  return %2 : tensor<1x5x5x?xf32>
}
```

```console
$ mlir-opt depthwise.mlir --pass-pipeline='builtin.module(func.func(tosa-to-linalg-named))'
```

**2. `tosa.conv2d`, wrong values.** `conv2d-run.mlir` has an input with 1 channel and a kernel with 3 output channels:
```mlir
func.func private @printMemrefF32(tensor<*xf32>)
func.func @conv2d(%input: tensor<1x2x2x1xf32>) -> tensor<1x2x2x?xf32> {
  %weights = "tosa.const"() <{values = dense<[[[[1.0]]], [[[2.0]]], [[[3.0]]]]> : tensor<3x1x1x1xf32>}> : () -> tensor<3x1x1x1xf32>
  %bias = "tosa.const"() <{values = dense<[10.0, 20.0, 30.0]> : tensor<3xf32>}> : () -> tensor<3xf32>
  %zp = "tosa.const"() <{values = dense<0.0> : tensor<1xf32>}> : () -> tensor<1xf32>
  %0 = tosa.conv2d %input, %weights, %bias, %zp, %zp pad([0, 0, 0, 0]) stride([1, 1]) dilation([1, 1]) acc_type(f32) : (tensor<1x2x2x1xf32>, tensor<3x1x1x1xf32>, tensor<3xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x2x2x?xf32>
  return %0 : tensor<1x2x2x?xf32>
}
func.func @main() {
  %input = arith.constant dense<[[[[1.0], [2.0]], [[3.0], [4.0]]]]> : tensor<1x2x2x1xf32>
  %0 = call @conv2d(%input) : (tensor<1x2x2x1xf32>) -> tensor<1x2x2x?xf32>
  %1 = tensor.cast %0 : tensor<1x2x2x?xf32> to tensor<*xf32>
  call @printMemrefF32(%1) : (tensor<*xf32>) -> ()
  return
}
```

```console
$ mlir-opt conv2d-run.mlir --pass-pipeline='builtin.module(func.func(tosa-to-linalg-named,tosa-to-linalg,tosa-to-arith),one-shot-bufferize{bufferize-function-boundaries},func.func(convert-linalg-to-loops),expand-strided-metadata,lower-affine,convert-scf-to-cf,convert-cf-to-llvm,convert-arith-to-llvm,finalize-memref-to-llvm,convert-func-to-llvm,reconcile-unrealized-casts)' | mlir-runner -e main -entry-point-result=void -shared-libs=$LLVM_BUILD/lib/libmlir_runner_utils.so,$LLVM_BUILD/lib/libmlir_c_runner_utils.so
```

**3. A whole compile.** `tosa-infer-shapes` makes the number of channels static, and both `--tosa-to-linalg-pipeline` and IREE run it first. It does not enter the regions of ops of other dialects. IREE converts `tosa.cond_if` to `scf.if` before it runs that pipeline, so a convolution in a `tosa.cond_if` still has its dynamic type. `depthwise-in-cond.mlir`:
```mlir
func.func @depthwise(%cond: tensor<i1>, %input: tensor<1x2x2x2xf32>) -> tensor<1x2x2x?xf32> {
  %weights = "tosa.const"() <{values = dense<[[[[1.0, 2.0], [3.0, 4.0]]]]> : tensor<1x1x2x2xf32>}> : () -> tensor<1x1x2x2xf32>
  %bias = "tosa.const"() <{values = dense<0.0> : tensor<4xf32>}> : () -> tensor<4xf32>
  %zp = "tosa.const"() <{values = dense<0.0> : tensor<1xf32>}> : () -> tensor<1xf32>
  %0 = "tosa.cond_if"(%cond, %input) ({
  ^bb0(%x: tensor<1x2x2x2xf32>):
    %1 = tosa.depthwise_conv2d %x, %weights, %bias, %zp, %zp pad([0, 0, 0, 0]) stride([1, 1]) dilation([1, 1]) acc_type(f32) : (tensor<1x2x2x2xf32>, tensor<1x1x2x2xf32>, tensor<4xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x2x2x?xf32>
    tosa.yield %1 : tensor<1x2x2x?xf32>
  }, {
  ^bb0(%x: tensor<1x2x2x2xf32>):
    %1 = tosa.depthwise_conv2d %x, %weights, %bias, %zp, %zp pad([0, 0, 0, 0]) stride([1, 1]) dilation([1, 1]) acc_type(f32) : (tensor<1x2x2x2xf32>, tensor<1x1x2x2xf32>, tensor<4xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x2x2x?xf32>
    %2 = tosa.negate %1, %zp, %zp : (tensor<1x2x2x?xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x2x2x?xf32>
    tosa.yield %2 : tensor<1x2x2x?xf32>
  }) : (tensor<i1>, tensor<1x2x2x2xf32>) -> tensor<1x2x2x?xf32>
  return %0 : tensor<1x2x2x?xf32>
}
```

```console
$ iree-compile --output-format=vm-bytecode --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=generic depthwise-in-cond.mlir -o out.vmfb
$ mlir-opt depthwise-in-cond.mlir --pass-pipeline='builtin.module(func.func(tosa-to-scf),tosa-to-linalg-pipeline{validation=false})'
```

All inputs verify. `depthwise.mlir` also passes `tosa-validate` for TOSA 1.1 with the `dynamic` extension.

## Expected behaviour

The number of output channels comes from the kernel. The first and the third reproducer should be converted, as they are when the result type is static (`1x5x5x33` and `1x2x2x4`). In the third one, the static 1x1 convolution is decomposed before `tosa-to-linalg-named` runs; with only `tosa-to-scf,tosa-to-linalg-named` the static type succeeds as well and the dynamic one fails. The second should print the values that it prints with the static result type `1x2x2x3`, or with `tosa-infer-shapes` in front:

```
sizes = [1, 2, 2, 3]
[[[[11,     22,     33],
   [12,     24,     36]],
  [[13,     26,     39],
   [14,     28,     42]]]]
```

## Actual behaviour

1. The pass writes a `tensor.empty` with a static type and one dynamic size:
```
depthwise.mlir:4:8: error: 'tensor.empty' op incorrect number of dynamic sizes, has 1, expected 0
depthwise.mlir:4:8: note: see current operation: %4 = "tensor.empty"(%3) : (index) -> tensor<1x5x5x3x11xf32>
```

2. The result has one channel, because the input has one, and the values are wrong. `mlir-runner` exits with 0:
```
sizes = [1, 2, 2, 1]
[[[[11],
   [14]],
  [[20],
   [26]]]]
```
The lowered loops also write past the end of that buffer. With `generate-runtime-verification` after `convert-linalg-to-loops`, the program aborts (exit code 134; with the static result type it exits with 0):
```
ERROR: Runtime op verification failed
memref.store %2, %alloc[%arg1, %arg2, %arg3, %arg4] : memref<1x2x2x?xf32>
^ out-of-bounds access
```

3. Both commands fail; `iree-compile` prints:
```
depthwise-in-cond.mlir:7:10: error: 'tensor.empty' op incorrect number of dynamic sizes, has 1, expected 0
depthwise-in-cond.mlir:7:10: note: see current operation: %20 = "tensor.empty"(%19) : (index) -> tensor<1x2x2x2x2xf32>
```

A `tosa.conv2d` with a dynamic number of channels in the same place fails in the canonicalizer, which both pipelines run right after `tosa-to-linalg-named`: `'linalg.generic' op inferred input/output operand #1 has shape's dimension #3 to be 3, but found 1`.

`@conv2d_static` of `mlir/test/Dialect/Tosa/tosa-infer-shapes.mlir`, unchanged, shows the same size: with a kernel of `5x3x6x3`, `tosa-to-linalg-named` alone gives the result `tensor.dim %arg0, %c3` channels, which is 3 instead of 5. `@conv3d_static` of the same file shows the same for `tosa.conv3d`: with a kernel of `5x3x6x4x3` the result gets `tensor.dim %arg0, %c4` channels, again 3 instead of 5.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `inferDynamicDimsForConv`, `tosa depthwise_conv2d dynamic channel tensor.empty`, `tosa.depthwise_conv2d dynamic output channel`, `tosa.conv2d dynamic output channel` and `tosa-to-linalg-named dynamic crash` on 2026-12-25; no report of this bug found.
- PR #73240 made `inferDynamicDimsForConv` look at the result type to decide which dimensions need a size. The size of the channel dimension still comes from the input. Its author wanted this handled in the lowering as well as in `tosa-infer-shapes`, because the lowering "currently produces invalid IR for inputs that pass all the verifiers".
- Same class, other op: #254412 (`tosa.gather`).

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`inferDynamicDimsForConv` computes the height and the width, and takes the size of every other dynamic dimension of the result from the same dimension of the input. That is right for the batch, but not for the channels: `tosa.conv2d` has as many as dimension 0 of the kernel, `tosa.depthwise_conv2d` has the input channels times the multiplier.

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/TosaToLinalg/TosaToLinalgNamed.cpp#L352-L359

`ConvConverter` uses the sizes for the result:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/TosaToLinalg/TosaToLinalgNamed.cpp#L602-L603

`DepthwiseConvConverter` also passes them to a 5-D intermediate tensor whose last two dimensions are static, which gives the invalid `tensor.empty`:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/TosaToLinalg/TosaToLinalgNamed.cpp#L703-L717

`tosa-infer-shapes` skips every op that is not in the TOSA dialect, with its regions:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Tosa/Transforms/TosaInferShapes.cpp#L321-L323

**Possible fix direction (hypothesis, not compiled):**

Both converters require a static kernel, so the number of output channels is a constant that `inferDynamicDimsForConv` could take from the kernel. The 5-D tensor needs only the dynamic sizes of the first three dimensions. Both parts are needed: with the right number of channels the 5-D tensor would still get one size too many, and changing only the 5-D tensor would leave the final result of `tosa.depthwise_conv2d` with the wrong size.

</details>
