> Draft, not filed. I do not plan to file it unless someone asks. F373.
> Lower because I found no real use of `i128` for this operation: the widest input that TOSA defines for `tosa.rescale` is `i48`. The default upstream TOSA pipeline and IREE both reject `i128` during target validation, with a clear message.

# [fuzzer-found][mlir][tosa] tosa-to-arith sign-extends a tosa.apply_scale value that is wider than 64 bits to i64 (invalid IR)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`i128.mlir` is `@apply_scale_test_i64` of `mlir/test/Conversion/TosaToArith/tosa-to-arith.mlir`; I only changed `i64` to `i128`:
```mlir
func.func @apply_scale_test_i128(%arg0 : i128, %arg1 : i32, %arg2 : i8) -> (i32) {
  %res = tosa.apply_scale %arg0, %arg1, %arg2 rounding_mode<DOUBLE_ROUND> : (i128, i32, i8) -> i32
  return %res : i32
}
```

```console
$ mlir-opt i128.mlir --tosa-to-arith=include-apply-rescale=true
```

`tosa-to-linalg` writes such an op for a `tosa.rescale` with an `i128` input. For a second example I changed `i48` to `i128` in `@rescale_i48_unsigned_output_implicit` of `mlir/test/Conversion/TosaToLinalg/tosa-to-linalg.mlir` and returned the `tensor<2xi8>` result. It fails in the same way with `--pass-pipeline='builtin.module(func.func(tosa-to-linalg,tosa-to-arith{include-apply-rescale=true}))'`.

## Expected behaviour

The operand type of `tosa.apply_scale` accepts integers of any width. The pattern should convert the op or fail to match, so that the pass reports it cleanly.

## Actual behaviour

```
i128.mlir:2:10: error: 'arith.extsi' op operand type 'i128' and result type 'i64' are cast incompatible
  %res = tosa.apply_scale %arg0, %arg1, %arg2 rounding_mode<DOUBLE_ROUND> : (i128, i32, i8) -> i32
         ^
i128.mlir:2:10: note: see current operation: %4 = "arith.extsi"(%arg0) : (i128) -> i64
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ApplyScaleGenericOpConverter`, `tosa.apply_scale extsi`, `mlir tosa-to-arith apply_scale crash`, `tosa.apply_scale i64 wide integer` and `tosa.apply_scale` on 2026-12-25; no report of this bug found.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`ApplyScaleGenericOpConverter` extends the value whenever its element type is not `i64`:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/TosaToArith/TosaToArith.cpp#L88-L93

With `use-32-bit=true` the result is the same, because the 32-bit pattern gives up on values wider than 32 bits and leaves them to this one.

**Possible fix direction (hypothesis, not compiled):**

Compare the bit widths: extend below 64, use the value as it is at 64, and return `notifyMatchFailure` above.

</details>
