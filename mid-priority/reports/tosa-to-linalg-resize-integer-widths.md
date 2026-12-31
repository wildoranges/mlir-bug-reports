> **Draft note (delete before filing).** Draft, not filed. F544, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `tosa-to-linalg` (and `tosa-to-linalg-pipeline`, even after `tosa-validate` passes) emits invalid `arith.extsi` or `arith.muli` IR for integer `BILINEAR` `tosa.resize` when result bitwidth is not strictly greater than input bitwidth or is less than 32. Although TOSA 1.0 restricts integer `BILINEAR` resize to `(i8, i32)` and `(i16, i48)`, `tosa-validate` (`pro_int`, strict) accepts `i8 -> i8` `BILINEAR` (and `torch-mlir`'s `torch-backend-to-tosa-backend-pipeline` emits it for `si8` bilinear interpolate), after which `tosa-to-linalg-pipeline` and `iree-compile` emit invalid IR.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][tosa] tosa-to-linalg emits invalid arith.extsi / arith.muli for integer BILINEAR tosa.resize with unsupported output widths

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`i8-to-i8-upsample.mlir`:
```mlir
func.func @resize_bilinear_i8_to_i8_2x2(%arg0: tensor<1x2x2x1xi8>) -> tensor<1x4x4x1xi8> {
  %scale = tosa.const_shape values(dense<[4, 2, 4, 2]> : tensor<4xindex>) : () -> !tosa.shape<4>
  %offset = tosa.const_shape values(dense<[-1, -1]> : tensor<2xindex>) : () -> !tosa.shape<2>
  %border = tosa.const_shape values(dense<[1, 1]> : tensor<2xindex>) : () -> !tosa.shape<2>
  %output = tosa.resize %arg0, %scale, %offset, %border mode<BILINEAR> : (tensor<1x2x2x1xi8>, !tosa.shape<4>, !tosa.shape<2>, !tosa.shape<2>) -> tensor<1x4x4x1xi8>
  return %output : tensor<1x4x4x1xi8>
}
```

Command:
```console
$ mlir-opt i8-to-i8-upsample.mlir --pass-pipeline='builtin.module(tosa-to-linalg-pipeline)'
```

This is adapted from `@resize_dyn` in `mlir/test/Conversion/TosaToLinalg/tosa-to-linalg-resize.mlir` (static batch `1` and result element type `i8` instead of `i32`). Changing the result type to `i16` and running `--pass-pipeline='builtin.module(func.func(tosa-to-linalg))'` hits the second symptom (`arith.muli` operand type mismatch between `i16` and `i32`).

## Expected behaviour

Either `tosa-validate` rejects non-spec integer `BILINEAR` type pairs (like `i8 -> i8`, which is only valid for `NEAREST_NEIGHBOR` in TOSA 1.0), and `GenericResizeConverter` in `tosa-to-linalg` rejects unsupported integer width combinations cleanly via `notifyMatchFailure` rather than emitting invalid `arith.extsi` or `arith.muli` ops. With `i8 -> i32`, both `tosa-to-linalg` and `tosa-to-linalg-pipeline` succeed.

## Actual behaviour

`i8-to-i8-upsample.mlir` passes `tosa-attach-target{profiles=pro_int},tosa-validate{strict-op-spec-alignment=true}` (exit 0), and then `tosa-to-linalg-pipeline` fails verification on the IR emitted by `GenericResizeConverter`:

```
i8-to-i8-upsample.mlir:5:13: error: 'arith.extsi' op operand type 'i8' and result type 'i8' are cast incompatible
  %output = tosa.resize %arg0, %scale, %offset, %border mode<BILINEAR> : (tensor<1x2x2x1xi8>, !tosa.shape<4>, !tosa.shape<2>, !tosa.shape<2>) -> tensor<1x4x4x1xi8>
            ^
i8-to-i8-upsample.mlir:5:13: note: see current operation: %52 = "arith.extsi"(%48) : (i8) -> i8
```

With `i8 -> i16` and `--pass-pipeline='builtin.module(func.func(tosa-to-linalg))'`, `arith.extsi` succeeds but `arith.muli` mixes `i16` and `i32`:

```
i8-to-i16-bilinear.mlir:5:13: error: 'arith.muli' op requires the same type for all operands and results
  %output = tosa.resize %arg0, %scale, %offset, %border mode<BILINEAR> : (tensor<1x2x2x1xi8>, !tosa.shape<4>, !tosa.shape<2>, !tosa.shape<2>) -> tensor<1x4x4x1xi16>
            ^
i8-to-i16-bilinear.mlir:5:13: note: see current operation: %57 = "arith.muli"(%52, %56) <{overflowFlags = #arith.overflow<none>}> : (i16, i32) -> i16
```

With `--verify-each=false`, `tosa-to-linalg` exits 0 and leaves the invalid `"arith.extsi"` / `"arith.muli"` in the output. Downstream, `torch-mlir`'s `torch-backend-to-tosa-backend-pipeline` emits `i8 -> i8` `mode<BILINEAR>` for `si8` `torch.aten.__interpolate.size_list_scale_list`, which then fails `tosa-to-linalg-pipeline` with the same `arith.extsi` error; `iree-compile --iree-input-type=tosa` (IREE `d7527a5cff72`) also fails with the same error on `i8-to-i8-upsample.mlir` while succeeding on `i8 -> i32`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `GenericResizeConverter`, `tosa.resize extsi`, `tosa.resize muli`, `tosa-to-linalg resize bilinear`, and `tosa.resize integer output` on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

In `GenericResizeConverter::matchAndRewrite`, the integer `BILINEAR` branch unconditionally creates `arith::ExtSIOp` from the input element type to `resultETy`, and only sign-extends the `i32` delta and scale values when `resultETy` is strictly wider than 32 bits:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp#L2572-L2600

Separately, the TOSA compliance table lists `(i8, i8)` and `(i16, i16)` for `tosa.resize` without distinguishing `NEAREST_NEIGHBOR` from `BILINEAR`, so `tosa-validate` passes `i8 -> i8` `BILINEAR`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/Tosa/IR/TosaComplianceData.h.inc#L528-L534

**Possible fix direction (not tried):**

In `GenericResizeConverter::matchAndRewrite`, reject integer `BILINEAR` resizes with `notifyMatchFailure` unless both element types are signless integers satisfying `resultWidth > inputWidth && resultWidth >= 32`. In addition, check `mode` against allowed input/output integer type pairs in `TosaValidation` / `TosaProfileCompliance`.

</details>
