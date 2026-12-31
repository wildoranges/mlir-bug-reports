> **Draft note (delete before filing).** Draft, not filed. F630, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High: upstream's default `--tosa-to-linalg-pipeline` (with TOSA 1.0 `tosa-validate` enabled) and full `iree-compile` (`--iree-input-type=tosa --iree-hal-target-backends=llvm-cpu`, IREE `d7527a5cff72`) both fail with invalid IR on a completely static, TOSA 1.0-valid `i16 -> i48` 1x1 bilinear `tosa.resize`.
> Against it: no real-world model producer was found (`torch-mlir`'s `convertResizeOp` keeps the input element type; TFLite importer was not checked); the reproducer is `@unary_resize_bilinear_i32` from `tosa-to-linalg-resize.mlir` with only `i8 -> i32` changed to `i16 -> i48`; and the symptom is a verifier error, not a crash or wrong result.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][tosa] tosa-to-linalg emits invalid arith.muli for 1x1 bilinear tosa.resize with i16->i48 (hardcoded i32 scale constants)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux
- IREE runs: `d7527a5cff72` (`iree-opt` and `iree-compile`, assertions on)

## Reproducer

Caveats up front: no real model producer was found (`torch-mlir`'s `convertResizeOp` uses the input element type as the result type; other frontends were not checked), and the failure is a verifier error rather than a crash or wrong result. The reproducer is a fully static, TOSA 1.0-valid operation (`i16 -> i48` is a standard TOSA 1.0 integer profile combination for `tosa.resize` and passes `tosa-validate`).

`unary-i48.mlir` is `@unary_resize_bilinear_i32` from `mlir/test/Conversion/TosaToLinalg/tosa-to-linalg-resize.mlir` with only the element types changed from `i8 -> i32` to `i16 -> i48`:

```mlir
func.func @unary_resize_bilinear_i48(%arg0 : tensor<3x1x1x7xi16>) -> tensor<3x1x1x7xi48> {
  %scale = tosa.const_shape values(dense<[2, 1, 2, 1]> : tensor<4xindex>) : () -> !tosa.shape<4>
  %offset = tosa.const_shape values(dense<0> : tensor<2xindex>) : () -> !tosa.shape<2>
  %border = tosa.const_shape values(dense<0> : tensor<2xindex>) : () -> !tosa.shape<2>
  %resize = tosa.resize %arg0, %scale, %offset, %border mode<BILINEAR> : (tensor<3x1x1x7xi16>, !tosa.shape<4>, !tosa.shape<2>, !tosa.shape<2>) -> tensor<3x1x1x7xi48>
  return %resize : tensor<3x1x1x7xi48>
}
```

Commands:
```console
$ mlir-opt unary-i48.mlir --tosa-to-linalg-pipeline
$ mlir-opt unary-i48.mlir --pass-pipeline='builtin.module(func.func(tosa-to-linalg))'
$ iree-opt unary-i48.mlir --iree-tosa-input-transformation-pipeline
$ iree-compile unary-i48.mlir --iree-input-type=tosa --iree-hal-target-backends=llvm-cpu -o /dev/null
```

## Expected behaviour

`tosa.resize` with `i16` input and `i48` output is a valid TOSA 1.0 `pro_int` bilinear resize and passes `tosa-validate`. `tosa-to-linalg` should emit valid `arith.muli` ops whose scale constants have the result element type (`i48`), as `GenericResizeConverter` already does for non-1x1 shapes.

Controls verified on the same commit and IREE build:
- `@unary_resize_bilinear_i32` (same 1x1x1x7 shape with `i8 -> i32`) passes `--tosa-to-linalg-pipeline` and `iree-compile` (exit 0).
- The same `i16 -> i48` bilinear resize with non-1x1 spatial shape (`tensor<3x2x2x7xi16> -> tensor<3x3x3x7xi48>`, lowered by `GenericResizeConverter`) passes `--tosa-to-linalg-pipeline` and `iree-compile` (exit 0).

## Actual behaviour

All four commands pass TOSA validation (where run) and fail in `tosa-to-linalg` with exit code 1 because `ResizeUnaryConverter` multiplies the `i48` value by a hardcoded `i32` scale constant:

```
unary-i48.mlir:5:13: error: 'arith.muli' op requires the same type for all operands and results
  %resize = tosa.resize %arg0, %scale, %offset, %border mode<BILINEAR> : (tensor<3x1x1x7xi16>, !tosa.shape<4>, !tosa.shape<2>, !tosa.shape<2>) -> tensor<3x1x1x7xi48>
            ^
unary-i48.mlir:5:13: note: see current operation: %8 = "arith.muli"(%6, %7) <{overflowFlags = #arith.overflow<none>}> : (i48, i32) -> i48
```

With `--verify-each=false`, `tosa-to-linalg` exits 0 leaving the invalid `i48 * i32` ops in the `linalg.generic` body:

```mlir
    ^bb0(%arg1: i16, %arg2: i48):
      %7 = "arith.extsi"(%arg1) : (i16) -> i48
      %8 = "arith.constant"() <{value = 2 : i32}> : () -> i32
      %9 = "arith.muli"(%7, %8) <{overflowFlags = #arith.overflow<none>}> : (i48, i32) -> i48
      %10 = "arith.constant"() <{value = 2 : i32}> : () -> i32
      %11 = "arith.muli"(%9, %10) <{overflowFlags = #arith.overflow<none>}> : (i48, i32) -> i48
      "linalg.yield"(%11) : (i48) -> ()
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ResizeUnaryConverter`, `"tosa.resize" "arith.muli"`, `"tosa.resize" "tosa-to-linalg"`, `tosa resize i48`, and checked commits to `TosaToLinalg.cpp` on 2026-12-29; no report of this bug found.
- Earlier resize lowering fixes (PRs #88514, #184799, #193821) modified `GenericResizeConverter` and did not touch `ResizeUnaryConverter`.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`ResizeUnaryConverter` sign-extends the input element to `resultTy.getElementType()` (`i48`), then creates `scaleY` and `scaleX` with `b.getI32IntegerAttr(...)` and multiplies directly:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp#L2215-L2230

By contrast, `GenericResizeConverter` checks whether `resultETy` is wider than the scale type and sign-extends the scale operands to `resultETy` before multiplying:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp#L2585-L2593

**Possible fix direction (not tried):**

Create `scaleY` and `scaleX` with `b.getIntegerAttr(resultTy.getElementType(), scale[0])` and `b.getIntegerAttr(resultTy.getElementType(), scale[2])`.

*(Minor separate note on the neighboring pattern `MaterializeResizeBroadcast`, immediately below `ResizeUnaryConverter` at lines 2267 and 2307–2316: when a broadcasting `tosa.resize` has a dynamic output height or width such as `tensor<?x1x1x7xi8> -> tensor<?x?x5x7xi32>`, `MaterializeResizeBroadcast` only collects dynamic dims for batch and channels and creates an invalid `tensor.empty` with too few dynamic size operands. That case is much weaker: `tosa-infer-shapes` resolves consistent shapes and `tosa-validate` rejects broadcasting resize outputs.)*

</details>
