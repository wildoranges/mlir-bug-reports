> **Draft note (delete before filing).** F390, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 1: the complete default `--tosa-to-linalg-pipeline` rejects a valid program, as for [F279](fuse-elementwise-expand-shape-changes-result-type.md). Without this optional decomposition the rest of the pipeline accepts it. What speaks against it: nothing was found that gives the result of `tosa.depthwise_conv2d` an encoding, I added it to an upstream test, and the failure is an error and not a silent miscompile.
> The input pipeline of IREE for TOSA has this pass too, and `iree-compile --compile-to=input` fails in the same way with a string as the encoding. IREE does not support such an encoding on a function boundary anyway, so do not name IREE.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][tosa] tosa-optional-decompositions drops the encoding of the result of a 1x1 tosa.depthwise_conv2d (--tosa-to-linalg-pipeline rejects a valid program)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`depthwise.mlir`:
```mlir
#SP = #sparse_tensor.encoding<{ map = (d0, d1, d2, d3) -> (d0 : dense, d1 : dense, d2 : dense, d3 : compressed) }>
func.func @depthwise_conv2d_as_mul(%arg0: tensor<4x10x10x2xf32>, %arg1: tensor<1x1x2x3xf32>, %arg2: tensor<6xf32>) -> tensor<4x10x10x6xf32, #SP> {
  %zp = "tosa.const"() <{values = dense<0.0> : tensor<1xf32>}> : () -> tensor<1xf32>
  %0 = tosa.depthwise_conv2d %arg0, %arg1, %arg2, %zp, %zp pad([0, 0, 0, 0]) stride([1, 1]) dilation([1, 1]) acc_type(f32) : (tensor<4x10x10x2xf32>, tensor<1x1x2x3xf32>, tensor<6xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<4x10x10x6xf32, #SP>
  return %0 : tensor<4x10x10x6xf32, #SP>
}
```

Command:
```console
$ mlir-opt depthwise.mlir --tosa-to-linalg-pipeline
```

`mlir-opt depthwise.mlir --tosa-optional-decompositions` alone gives the same error.

The input verifies, and `tosa-validate` accepts it with the options of the pipeline. It is `@depthwise_conv2d_as_mul` of `mlir/test/Dialect/Tosa/tosa-decompose-depthwise.mlir`; I only added the encoding to the result. I ran the commands shown here and below on the commit above.

## Expected behaviour

Valid IR. With a 3x3 kernel, which this decomposition does not take, the same pipeline succeeds: `tosa-infer-shapes` adds a `tensor.cast` to the encoded type.

The program below shows that this result type is meaningful. `program.mlir` prints the sparse result of a small convolution:

```mlir
#SP = #sparse_tensor.encoding<{ map = (d0, d1, d2, d3) -> (d0 : dense, d1 : dense, d2 : dense, d3 : compressed) }>
func.func @conv(%x: tensor<1x2x2x1xf32>, %w: tensor<1x1x1x2xf32>, %b: tensor<2xf32>) -> tensor<1x2x2x2xf32, #SP> {
  %zp = "tosa.const"() <{values = dense<0.0> : tensor<1xf32>}> : () -> tensor<1xf32>
  %0 = tosa.depthwise_conv2d %x, %w, %b, %zp, %zp pad([0, 0, 0, 0]) stride([1, 1]) dilation([1, 1]) acc_type(f32) : (tensor<1x2x2x1xf32>, tensor<1x1x1x2xf32>, tensor<2xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x2x2x2xf32, #SP>
  return %0 : tensor<1x2x2x2xf32, #SP>
}
func.func @main() {
  %x = arith.constant dense<[[[[1.0], [0.0]], [[3.0], [4.0]]]]> : tensor<1x2x2x1xf32>
  %w = arith.constant dense<[[[[10.0, 100.0]]]]> : tensor<1x1x1x2xf32>
  %b = arith.constant dense<[0.0, 0.0]> : tensor<2xf32>
  %r = call @conv(%x, %w, %b) : (tensor<1x2x2x1xf32>, tensor<1x1x1x2xf32>, tensor<2xf32>) -> tensor<1x2x2x2xf32, #SP>
  sparse_tensor.print %r : tensor<1x2x2x2xf32, #SP>
  return
}
```

Without `tosa-optional-decompositions`, the other passes of `--tosa-to-linalg-pipeline` accept `program.mlir`. To run it I also left out `tosa-attach-target` and `tosa-validate`, because `mlir-runner` does not know the attribute that the first one puts on the module. It prints the right values:

```console
$ mlir-opt program.mlir --pass-pipeline='builtin.module(func.func(canonicalize,tosa-infer-shapes,tosa-make-broadcastable,tosa-to-linalg-named,canonicalize,tosa-layerwise-constant-fold,tosa-make-broadcastable,tosa-to-linalg))' | mlir-opt --sparsifier | mlir-runner -e main -entry-point-result=void -shared-libs=$LLVM_BUILD/lib/libmlir_c_runner_utils.so,$LLVM_BUILD/lib/libmlir_runner_utils.so
---- Sparse Tensor ----
nse = 6
dim = ( 1, 2, 2, 2 )
lvl = ( 1, 2, 2, 2 )
pos[3] : ( 0, 2, 2, 4, 6 )
crd[3] : ( 0, 1, 0, 1, 0, 1 )
values : ( 10, 100, 30, 300, 40, 400 )
----
```

## Actual behaviour

```
depthwise.mlir:5:3: error: type of return operand 0 ('tensor<4x10x10x6xf32>') doesn't match function result type ('tensor<4x10x10x6xf32, #sparse_tensor.encoding<{ map = (d0, d1, d2, d3) -> (d0 : dense, d1 : dense, d2 : dense, d3 : compressed) }>>') in function @depthwise_conv2d_as_mul
  return %0 : tensor<4x10x10x6xf32, #SP>
  ^
depthwise.mlir:5:3: note: see current operation: "func.return"(%10) : (tensor<4x10x10x6xf32>) -> ()
```

`mlir-opt program.mlir --tosa-to-linalg-pipeline` fails in the same way in `@conv`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `DepthwiseConv2DIsMul`, `DepthwiseConv2DIsMul encoding`, `tosa-optional-decompositions encoding`, `tosa-optional-decompositions depthwise`, `tosa tensor encoding lost`, `tosa.depthwise_conv2d decompose crash` on 2026-12-25; no report of this bug found.
- The same omission was fixed in the last pass of this pipeline: issue #62304 (`tosa-to-linalg` created `tensor.empty` without the encoding).
- Issue #181449 (fixed) was a crash of `tosa-infer-shapes` on a `tosa.while_loop` with a sparse operand; the regression test is `@while_with_sparse_tensor_encoding`.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`DepthwiseConv2DIsMul` builds the last type from the shape of the result and an element type, and replaces the op by a `tosa.add` of this type:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Tosa/Transforms/TosaDecomposeDepthwise.cpp#L174-L192

`tosa-infer-shapes` comes later in the pipeline. It adds a `tensor.cast` where a user needs the old type:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Tosa/Transforms/TosaInferShapes.cpp#L96-L122

`tosa-to-linalg-named` has a similar problem with this op if `tosa-infer-shapes` did not run before it: the `linalg.generic` for the bias has an init operand without the encoding. In the pipeline this does not happen.

**Possible fix direction (hypothesis):**

Add a `tensor.cast` if the type of the op is not the type of the replacement, or do not match if the result type has an encoding. I did not compile this.

</details>
