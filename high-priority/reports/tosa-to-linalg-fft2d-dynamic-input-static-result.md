> **Draft note (delete before filing).** Draft, not filed. F629, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High: `iree-compile` (`--iree-input-type=tosa --iree-hal-target-backends=llvm-cpu`, IREE `d7527a5cff72`) fails on a valid TOSA program that passes IREE's TOSA validation (and TOSA 1.1 `tosa-validate`); `tosa-infer-shapes` cannot eliminate the mismatch because the result is already more static than the input. Same class as #254412 (`tosa.gather`).
> Against it: no real model producer was found (`torch-mlir` and `onnx-mlir` do not emit `tosa.fft2d`); upstream's default `--tosa-to-linalg-pipeline` targets TOSA 1.0 and rejects dynamic dims before `tosa-to-linalg`; the `tensor.cast` making the first input dynamic was added to an upstream test; and the failure is a verifier error rather than a crash or wrong result.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][tosa] tosa-to-linalg builds linalg.generic init tensors from input shape but result types from op results for tosa.fft2d and tosa.rfft2d (invalid IR; iree-compile fails)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux
- IREE runs: `d7527a5cff72` (`iree-opt` and `iree-compile`, assertions on)

## Reproducer

Caveats up front: no real model producer was found (`torch-mlir` and `onnx-mlir` do not emit `tosa.fft2d`). The upstream default `--tosa-to-linalg-pipeline` targets TOSA 1.0 and rejects dynamic dimensions earlier in `tosa-validate`; the error triggers when running `tosa-to-linalg` directly, with TOSA 1.1 validation (`extensions=fft,dynamic`), with `--tosa-to-linalg-pipeline=validation=false`, or in IREE (`iree-opt` / `iree-compile`).

`fft2d.mlir` is `@test_fft2d` from `mlir/test/Dialect/Tosa/invalid_extension.mlir` (also in `ops.mlir`) with one edit: a `tensor.cast` relaxing the first operand from `tensor<1x4x8xf32>` to `tensor<1x?x8xf32>`, while the second operand and both results remain `tensor<1x4x8xf32>`:

```mlir
func.func @test_fft2d(%arg0: tensor<1x4x8xf32>, %arg1: tensor<1x4x8xf32>) -> (tensor<1x4x8xf32>, tensor<1x4x8xf32>) {
  %0 = tensor.cast %arg0 : tensor<1x4x8xf32> to tensor<1x?x8xf32>
  %1, %2 = tosa.fft2d %0, %arg1 inverse(false) : (tensor<1x?x8xf32>, tensor<1x4x8xf32>) -> (tensor<1x4x8xf32>, tensor<1x4x8xf32>)
  return %1, %2 : tensor<1x4x8xf32>, tensor<1x4x8xf32>
}
```

`rfft2d.mlir` triggers the same mistake in `RFFT2dConverter`:

```mlir
func.func @test_rfft2d(%arg0: tensor<1x4x8xf32>) -> (tensor<1x4x5xf32>, tensor<1x4x5xf32>) {
  %0 = tensor.cast %arg0 : tensor<1x4x8xf32> to tensor<1x?x8xf32>
  %1, %2 = tosa.rfft2d %0 : (tensor<1x?x8xf32>) -> (tensor<1x4x5xf32>, tensor<1x4x5xf32>)
  return %1, %2 : tensor<1x4x5xf32>, tensor<1x4x5xf32>
}
```

Commands:
```console
$ mlir-opt fft2d.mlir --pass-pipeline='builtin.module(func.func(tosa-to-linalg))'
$ mlir-opt fft2d.mlir --pass-pipeline='builtin.module(tosa-attach-target{specification_version=1.1.draft profiles=pro_fp extensions=fft,dynamic}, tosa-validate, func.func(tosa-to-linalg))'
$ mlir-opt rfft2d.mlir --pass-pipeline='builtin.module(func.func(tosa-to-linalg))'
$ iree-compile fft2d.mlir --iree-input-type=tosa --iree-hal-target-backends=llvm-cpu -o /dev/null
```

## Expected behaviour

`fft2d.mlir` is valid MLIR and passes TOSA 1.1 validation (`tosa.fft2d` has `SameOperandsAndResultShape`, where static and dynamic dimensions are compatible, and `FFT2dOp::verify` explicitly handles operands with different staticness). `tosa-to-linalg` should emit a valid `linalg.generic` whose `outs` init tensors match its result types (inserting `tensor.cast` when the inferred type differs from the op's declared result type, or failing to match cleanly).

On the all-static control (`@test_fft2d` without the `tensor.cast`) and the all-dynamic control (`@test_dynamic_fft2d` from `tosa-to-linalg.mlir`), `tosa-to-linalg`, `iree-opt`, and `iree-compile` all succeed.

## Actual behaviour

`tosa-to-linalg` succeeds in rewriting the op and leaves an invalid `linalg.generic` whose init tensors have type `tensor<1x?x8xf32>` while its results have type `tensor<1x4x8xf32>`:

```
fft2d.mlir:3:12: error: 'linalg.generic' op expected type of operand #2 ('tensor<1x?x8xf32>') to match type of corresponding result ('tensor<1x4x8xf32>')
  %1, %2 = tosa.fft2d %0, %arg1 inverse(false) : (tensor<1x?x8xf32>, tensor<1x4x8xf32>) -> (tensor<1x4x8xf32>, tensor<1x4x8xf32>)
           ^
```

The exact same error occurs with:
- `--pass-pipeline='builtin.module(func.func(tosa-infer-shapes,tosa-to-linalg))'` (`tosa-infer-shapes` cannot resolve it because the result shape is already static)
- `--tosa-to-linalg-pipeline=validation=false`
- `--pass-pipeline='builtin.module(tosa-attach-target{specification_version=1.1.draft profiles=pro_fp extensions=fft,dynamic}, tosa-validate, func.func(tosa-to-linalg))'` (`tosa-validate` accepts the op, then `tosa-to-linalg` fails)
- `iree-opt fft2d.mlir --iree-tosa-input-transformation-pipeline`
- `iree-compile fft2d.mlir --iree-input-type=tosa --iree-hal-target-backends=llvm-cpu -o /dev/null`

With `--verify-each=false`, `tosa-to-linalg` exits 0 with the mismatched `linalg.generic` still in the output. With the default `--tosa-to-linalg-pipeline` (TOSA 1.0), `tosa-validate` cleanly rejects the dynamic dimension first (`operand shape dimension cannot be dynamic when targeting TOSA specification version 1.0 or below`).

`rfft2d.mlir` fails identically in `RFFT2dConverter`:

```
rfft2d.mlir:3:12: error: 'linalg.generic' op expected type of operand #1 ('tensor<1x?x5xf32>') to match type of corresponding result ('tensor<1x4x5xf32>')
  %1, %2 = tosa.rfft2d %0 : (tensor<1x?x8xf32>) -> (tensor<1x4x5xf32>, tensor<1x4x5xf32>)
           ^
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `FFT2dConverter`, `RFFT2dConverter`, `"tosa.fft2d"`, `tosa fft2d dynamic`, and checked commits to `TosaToLinalg.cpp` on 2026-12-29; no report of this bug found.
- Related issue of the same class in another TOSA op: #254412 (`tosa.gather`).
- `FFT2dConverter` was introduced in PR #77005; PR #129273 added `FFT2dOp::verify`, which permits mixed static/dynamic operand shapes.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`FFT2dConverter` computes `outputType` solely from `input_real` and uses it to create the zero-initialized `genericOpOutputs`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp#L3437-L3460

It then builds `linalg::GenericOp` with `fft2d.getResultTypes()` instead of `{outputType, outputType}`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp#L3544-L3546

`RFFT2dConverter` does the same: it computes `outputType` from `input` for `genericOpOutputs`, then passes `rfft2d.getResultTypes()` directly to `linalg::GenericOp`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp#L3294-L3308
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp#L3405-L3407

`DestinationStyleOpInterface` verification requires each `outs` init operand's type to exactly match its corresponding result type.

**Possible fix direction (not tried):**

Build `linalg::GenericOp` with result types `{outputType, outputType}` (matching `genericOpOutputs`), and insert `tensor::CastOp` on each result when `outputType` differs from the corresponding declared result type of `fft2d`/`rfft2d` (or derive `outputType` using the static dimensions from the declared result types where available).

</details>
