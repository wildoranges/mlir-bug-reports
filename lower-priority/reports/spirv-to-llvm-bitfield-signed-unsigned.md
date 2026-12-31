> Draft, not filed. I do not plan to file it unless someone asks. F435.
> Lower because upstream runs `convert-spirv-to-llvm` only in a test pipeline. The input itself is written by existing code: the SPIR-V deserializer creates `si32` for `OpTypeInt 32 1`.
> `NotPattern` (`spirv.Not`) in the same file has the same mistake; no draft was written for it. The two could be one report.

# [fuzzer-found][mlir][spirv] convert-spirv-to-llvm uses unconverted operands and types for spirv.BitFieldInsert, BitFieldSExtract and BitFieldUExtract (invalid LLVM dialect ops for signed and unsigned integers)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`sextract.mlir`:
```mlir
spirv.func @bitfield_sextract_scalar_same_bit_width(%base: si32, %offset: si32, %count: si32) "None" {
  %0 = spirv.BitFieldSExtract %base, %offset, %count : si32, si32, si32
  spirv.Return
}
```

`uextract.mlir`:
```mlir
spirv.func @bitfield_uextract_scalar_same_bit_width(%base: ui32, %offset: ui32, %count: ui32) "None" {
  %0 = spirv.BitFieldUExtract %base, %offset, %count : ui32, ui32, ui32
  spirv.Return
}
```

`insert.mlir`:
```mlir
spirv.func @bitfield_insert_scalar_same_bit_width(%base: si32, %insert: si32, %offset: si32, %count: si32) "None" {
  %0 = spirv.BitFieldInsert %base, %insert, %offset, %count : si32, si32, si32
  spirv.Return
}
```

Commands:
```console
$ mlir-opt sextract.mlir --convert-spirv-to-llvm
$ mlir-opt uextract.mlir --convert-spirv-to-llvm
$ mlir-opt insert.mlir --convert-spirv-to-llvm
```

These are functions of `mlir/test/Conversion/SPIRVToLLVM/bitwise-ops-to-llvm.mlir`. I only changed the integer types (`i64` in the first one, `i32` in the others). I ran the commands on the commit above.

The SPIR-V deserializer keeps the width of an `OpTypeInt` and creates a signed integer when its signedness is 1, so `OpTypeInt 32 1` becomes `si32`. A module with such a `spirv.BitFieldSExtract` keeps the type through `mlir-translate --no-implicit-module --test-spirv-roundtrip`, and `--convert-spirv-to-llvm` then fails on it with the same error.

## Expected behaviour

The ops are converted as they are for `i32`. The type table in `mlir/docs/SPIRVToLLVMDialectConversion.md` maps `si<bitwidth>` and `ui<bitwidth>` to `!llvm.i<bitwidth>`, and `spirv.BitCount`, `spirv.BitReverse`, `spirv.BitwiseAnd` and `spirv.ShiftRightArithmetic` on `si32` are converted.

## Actual behaviour

```
sextract.mlir:2:8: error: 'llvm.mlir.constant' op attribute and type have different integer types: 'si32' vs. 'i32'
uextract.mlir:2:8: error: 'llvm.sub' op operand #1 must be signless integer or LLVM dialect-compatible vector of signless integer, but got 'ui32'
insert.mlir:2:8: error: 'llvm.sub' op operand #1 must be signless integer or LLVM dialect-compatible vector of signless integer, but got 'si32'
```

A vector `Base` fails, too, and so does a signless `Base` with an unsigned `Offset` and `Count`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `BitFieldSExtract`, `BitFieldSExtractPattern`, `BitFieldUExtract unsigned spirv-to-llvm`, `BitFieldInsert signed SPIRVToLLVM`, `"op attribute and type have different integer types"`, `SPIRVToLLVM si32`, `"must be signless integer" spirv-to-llvm` on 2026-12-28; no report of this bug found.
- PRs #245723, #245726 and #245727 (merged) fixed the same three patterns for a `Count` of 0 or of the full width, and #245723 also masked `Insert` to the field. PR #245105 (merged) fixed the type of the constants that `createIntegerConstant` creates. After them the patterns still read the operands from the original op.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observations:**

The three patterns read `Base`, `Insert`, `Offset` and `Count` from `op`, not from `adaptor`, so the new LLVM ops get operands of the SPIR-V types. For signless integers the two are the same:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/SPIRVToLLVM/SPIRVToLLVM.cpp#L486-L528

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/SPIRVToLLVM/SPIRVToLLVM.cpp#L725-L753

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/SPIRVToLLVM/SPIRVToLLVM.cpp#L790-L809

`BitFieldSExtractPattern` also creates the constant with the width of `Base` from the SPIR-V type (lines 738 to 744).

**Possible fix direction (not tried):**

Use the operands of `adaptor` in all three patterns, and `createIntegerConstant` for the constant in `BitFieldSExtractPattern`.

</details>
