> **Draft note (delete before filing).** Draft, not filed. F417, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 1: `iree-compile` (IREE `d7527a5cff72`) fails on a valid program. An upstream pass, `tosa-optional-decompositions`, also writes such a slice.
> Against it: a clean error; the inputs are changed upstream tests; `--tosa-convert-integer-type-to-signless` in front of the pass avoids it; TOSA itself has signless tensors only, and `tosa-validate` rejects `ui8`.
> [F325](tosa-slice-lowering-dynamic-result-type.md) is another bug at the same argument of the same op. It needs a change of its own.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][tosa] tosa-to-tensor creates an invalid tensor.extract_slice for a tosa.slice of unsigned integers

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`slice.mlir`:
```mlir
func.func @test_slice(%arg0: tensor<13x21x3xui8>) -> tensor<4x11x1xui8> {
  %size = tosa.const_shape values(dense<[4, 11, 1]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %start = tosa.const_shape values(dense<[6, 8, 0]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %2 = tosa.slice %arg0, %start, %size : (tensor<13x21x3xui8>, !tosa.shape<3>, !tosa.shape<3>) -> tensor<4x11x1xui8>
  return %2 : tensor<4x11x1xui8>
}
```

Command:
```console
$ mlir-opt slice.mlir --tosa-to-tensor
```

This is `@test_slice` of `mlir/test/Dialect/Tosa/ops.mlir`. I only changed the element type from `f32` to `ui8`. `ui32` fails in the same way.

A whole compile with IREE `d7527a5cff72` stops with the same error:

```console
$ iree-compile slice.mlir --iree-input-type=tosa --iree-hal-target-backends=llvm-cpu -o /dev/null
```

An upstream pass writes such a slice, too. `--tosa-optional-decompositions` creates a `tosa.slice` with the element type of the result when it decomposes a `tosa.transpose_conv2d`. `conv.mlir`:

```mlir
func.func @transpose_conv2d_strided_quantized(%arg0: tensor<2x17x15x3xi8>, %arg1: tensor<5x3x5x3xi8>, %arg2: tensor<5xui8>) -> (tensor<2x35x47x5xui8>) {
  %input_zp = "tosa.const"() <{values = dense<-22> : tensor<1xi8>}> : () -> tensor<1xi8>
  %weight_zp = "tosa.const"() <{values = dense<42> : tensor<1xi8>}> : () -> tensor<1xi8>
  %0 = tosa.transpose_conv2d %arg0, %arg1, %arg2, %input_zp, %weight_zp out_pad([0, 0, 0, 0]) stride([2, 3]) acc_type(i32) : (tensor<2x17x15x3xi8>, tensor<5x3x5x3xi8>, tensor<5xui8>, tensor<1xi8>, tensor<1xi8>) -> tensor<2x35x47x5xui8>
  return %0 : tensor<2x35x47x5xui8>
}
```

```console
$ mlir-opt conv.mlir --pass-pipeline='builtin.module(func.func(tosa-optional-decompositions,tosa-to-tensor))'
```

This gives the same error. It is `@transpose_conv2d_strided_quantized` of `mlir/test/Dialect/Tosa/tosa-decompose-transpose-conv.mlir`; I only changed the bias and the result from `i32` to `ui8`. With `i32` the command succeeds.

## Expected behaviour

A `tensor.extract_slice` on `i8`, with a conversion cast on each side. This is what the same pass writes for a `tosa.reshape` of `ui8` (`@test_reshape_samerank_unsigned` in `mlir/test/Conversion/TosaToTensor/tosa-to-tensor.mlir`). It also converts a `tosa.concat` of `ui8`.

## Actual behaviour

```
slice.mlir:4:8: error: expected element type to be 'i8'
  %2 = tosa.slice %arg0, %start, %size : (tensor<13x21x3xui8>, !tosa.shape<3>, !tosa.shape<3>) -> tensor<4x11x1xui8>
       ^
slice.mlir:4:8: note: see current operation: %1 = "tensor.extract_slice"(%0) <{operandSegmentSizes = array<i32: 1, 0, 0, 0>, static_offsets = array<i64: 6, 8, 0>, static_sizes = array<i64: 4, 11, 1>, static_strides = array<i64: 1, 1, 1>}> : (tensor<13x21x3xi8>) -> tensor<4x11x1xui8>
```

With `i8` the command succeeds. It also succeeds after `--tosa-convert-integer-type-to-signless`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the high-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/high-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `tosa.slice unsigned`, `SliceConverter tosa unsigned`, `tosa-to-tensor unsigned`, `"tosa-to-tensor" ui8`, `"tosa.slice" "expected element type to be"`, `"tosa.slice" ui8`, `TosaToTensor type converter signless`, `TosaToTensor in:title` on 2026-12-28; no report of this bug found.
- PR #91734 (merged 2024-05-28) added the type conversion to this pass, for `tosa.reshape` on unsigned integers.
- #204907 (open) is about element types too, but in the lowering of `tosa.reshape`, with a quantized type.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The pass has a type converter that turns `ui8` into `i8`. `SliceConverter` takes the input from the adaptor, so its type is converted:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/TosaToTensor/TosaToTensor.cpp#L280-L281

but it creates the slice with the original result type:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/TosaToTensor/TosaToTensor.cpp#L318-L322

`ReshapeConverter` and `ConcatConverter` convert the result type first:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/TosaToTensor/TosaToTensor.cpp#L411-L412

**Possible fix direction (hypothesis, not compiled):**

Use `getTypeConverter()->convertType` on the result type in `SliceConverter`, too.

</details>
