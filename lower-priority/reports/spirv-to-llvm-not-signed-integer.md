> **Draft note (delete before filing).** Draft, not filed. F605, lower priority. I do not plan to file it unless someone asks.
> Lower because upstream runs `convert-spirv-to-llvm` only in a test pipeline (`TestSPIRVCPURunnerPipeline`), no downstream pipeline was found that uses it, the input is hand-written, and the result is a clean verifier error. The `BitFieldInsertPattern`, `BitFieldSExtractPattern`, and `BitFieldUExtractPattern` patterns in the same file have the same oversight and are already tracked as a separate lower-priority finding; the two could be combined if filed.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][SPIRV] convert-spirv-to-llvm uses unconverted operand in NotPattern, emitting invalid llvm.xor on signed integers

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

Caveats up front:
- The failure is a clean verifier error (exit 1), not a crash or silent miscompilation.
- No production pipeline was found that runs `convert-spirv-to-llvm`; upstream only includes it in `mlir/test/lib/Pass/TestSPIRVCPURunnerPipeline.cpp`.
- The reproducer is hand-written (upstream tests in `mlir/test/Conversion/SPIRVToLLVM/bitwise-ops-to-llvm.mlir` only test signless integers for `spirv.Not`), and only scalar `si32` was run. (Note that the SPIR-V deserializer produces signed integer types such as `si32` when deserializing `OpTypeInt` with `Signedness = 1`, though that path was not run end-to-end here.)

`si32.mlir`:
```mlir
spirv.func @a(%x: si32) -> si32 "None" {
  %0 = spirv.Not %x : si32
  spirv.ReturnValue %0 : si32
}
```

Command:
```console
$ mlir-opt si32.mlir --convert-spirv-to-llvm
```

## Expected behaviour

According to `mlir/docs/SPIRVToLLVMDialectConversion.md` (lines 28–30), `si<bitwidth>` and `ui<bitwidth>` convert to signless `!llvm.i<bitwidth>`, and `spirv.Not` accepts any `SPIRV_Integer` (signless, signed, or unsigned). Other bitwise and arithmetic conversion tests in `mlir/test/Conversion/SPIRVToLLVM/` test signed and unsigned integers. `NotPattern` should emit `llvm.xor` using the converted signless `i32` operand from the adaptor.

## Actual behaviour

```
si32.mlir:2:8: error: 'llvm.xor' op operand #0 must be signless integer or LLVM dialect-compatible vector of signless integer, but got 'si32'
  %0 = spirv.Not %x : si32
       ^
si32.mlir:2:8: note: see current operation: %2 = "llvm.xor"(%0, %1) : (si32, i32) -> i32
```

With `--verify-each=false`, the pass exits 0 and leaves the invalid `llvm.xor` taking `(si32, i32) -> i32`:
```mlir
%0 = "builtin.unrealized_conversion_cast"(%arg0) : (i32) -> si32
%1 = "llvm.mlir.constant"() <{value = -1 : i32}> : () -> i32
%2 = "llvm.xor"(%0, %1) : (si32, i32) -> i32
```

Replacing `si32` with `i32` (and the unmodified upstream `@not_scalar` test from `mlir/test/Conversion/SPIRVToLLVM/bitwise-ops-to-llvm.mlir`) converts cleanly with exit code 0.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `NotPattern SPIRVToLLVM`, `"spirv.Not" signed`, `SPIRVToLLVM signed integer xor`, `"must be signless integer" spirv`, and checked recent commits to `mlir/lib/Conversion/SPIRVToLLVM/SPIRVToLLVM.cpp` on 2026-12-29; no report of this bug found.
- Related PR: PR #245105 (merged 2026-11-23) fixed signed constant attribute types in `SPIRVToLLVM`.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`NotPattern::matchAndRewrite` computes `dstType` and `mask` in the converted signless type, but passes the unconverted `notOp.getOperand()` instead of `adaptor.getOperand()` to `LLVM::XOrOp`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/SPIRVToLLVM/SPIRVToLLVM.cpp#L1908-L1921

By code inspection (not run in this report), three bitfield patterns in the same file have the same mistake, passing `op.getBase()` / `op.getInsert()` instead of `adaptor` operands (tracked separately as a lower-priority finding):
- `BitFieldInsertPattern`: https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/SPIRVToLLVM/SPIRVToLLVM.cpp#L510-L528
- `BitFieldSExtractPattern`: https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/SPIRVToLLVM/SPIRVToLLVM.cpp#L753
- `BitFieldUExtractPattern`: https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/SPIRVToLLVM/SPIRVToLLVM.cpp#L809

**Possible fix direction (not tried):**

Pass `adaptor.getOperand()` instead of `notOp.getOperand()` in `NotPattern` (and similarly use `adaptor` operands in the `BitField*` patterns).

</details>
