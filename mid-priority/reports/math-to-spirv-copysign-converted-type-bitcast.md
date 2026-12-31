> **Draft note (delete before filing).** Draft, not filed. F612, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: a registered pass (`convert-math-to-spirv`, whose patterns IREE also populates in `ConvertToSPIRV`) emits verifier-invalid `spirv.Bitcast` ops for valid `math.copysign` inputs whenever the SPIR-V type converter changes the float type (8-bit floats emulated as `i8`, or `f16` widened to `f32` when the target lacks `Float16`). Caveats: clean verifier error (not a crash or miscompilation); requires non-`Kernel` target environments with specific capabilities; no real program or upstream pipeline was shown to reach this; and during review of PR #148811 (which added 8-bit float emulation as integers), reviewers noted that small-float math is typically expected to be software-emulated earlier.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][SPIRV] convert-math-to-spirv emits invalid spirv.Bitcast for math.copysign when the type converter changes the float type

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

Caveats up front:
- The failure is a clean verifier error (exit 1), not a crash or silent wrong value. For the 8-bit float cases, the bit-manipulation logic itself operates on 8-bit integers, only wrapped in redundant same-type `spirv.Bitcast` ops; for the `f16` case without `Float16`, the bitcast operands and results disagree in bitwidth (96 vs 48 bits).
- Specific non-`Kernel` target environments are required: `Int8` without `Float8EXT` for 8-bit floats, and `Int16` without `Float16` for `f16`. (On `Kernel` targets, `CopySignPattern` defers to `spirv.CL.copysign`.)
- No upstream registered pipeline uses `convert-math-to-spirv` (IREE populates its patterns in `ConvertToSPIRV`, though no real program reaching this pattern with these types was checked).
- For 8-bit floats specifically, during the review of PR #148811 (which added fp8-to-integer type conversion), a reviewer noted the expectation that small-float operations would generally be software-emulated earlier; however, no such precondition is documented on the pass or pattern, and `emulateUnsupportedFloatTypes` is enabled by default in `SPIRVConversionOptions` with no pass option to disable it.
- The reproducers are adapted from `@copy_sign_scalar` and `@copy_sign_vector` in `mlir/test/Conversion/MathToSPIRV/math-to-core-spirv.mlir`: replacing `f32`/`f16` with `f8E4M3FN` and adding `Int8` to capabilities, or removing `Float16` from the `vector<3xf16>` test's capabilities.

`scalar-f8.mlir`:
```mlir
module attributes { spirv.target_env = #spirv.target_env<#spirv.vce<v1.0, [Float16, Int16, Int8], []>, #spirv.resource_limits<>> } {
func.func @copy_sign_scalar(%value: f8E4M3FN, %sign: f8E4M3FN) -> f8E4M3FN {
  %0 = math.copysign %value, %sign : f8E4M3FN
  return %0: f8E4M3FN
}
}
```

`vector-f8.mlir`:
```mlir
module attributes { spirv.target_env = #spirv.target_env<#spirv.vce<v1.0, [Float16, Int16, Int8], []>, #spirv.resource_limits<>> } {
func.func @copy_sign_vector(%value: vector<3xf8E4M3FN>, %sign: vector<3xf8E4M3FN>) -> vector<3xf8E4M3FN> {
  %0 = math.copysign %value, %sign : vector<3xf8E4M3FN>
  return %0: vector<3xf8E4M3FN>
}
}
```

`vector-f16-no-float16.mlir`:
```mlir
module attributes { spirv.target_env = #spirv.target_env<#spirv.vce<v1.0, [Int16], []>, #spirv.resource_limits<>> } {
func.func @copy_sign_vector(%value: vector<3xf16>, %sign: vector<3xf16>) -> vector<3xf16> {
  %0 = math.copysign %value, %sign : vector<3xf16>
  return %0: vector<3xf16>
}
}
```

Commands:
```console
$ mlir-opt scalar-f8.mlir --convert-math-to-spirv
$ mlir-opt vector-f8.mlir --convert-math-to-spirv
$ mlir-opt vector-f16-no-float16.mlir --convert-math-to-spirv
```

## Expected behaviour

`CopySignPattern` should derive its integer mask width and bitcast decisions from the converted type (skipping redundant `spirv.Bitcast` when the converted type is already an integer, and using the converted width when a float is widened), or return match failure when the converted type differs from the original float type, rather than emitting invalid `spirv.Bitcast` operations.

## Actual behaviour

For `scalar-f8.mlir`:
```
scalar-f8.mlir:3:8: error: result type must be different from operand type
  %0 = math.copysign %value, %sign : f8E4M3FN
       ^
scalar-f8.mlir:3:8: note: see current operation: %4 = "spirv.Bitcast"(%1) : (i8) -> i8
```

For `vector-f8.mlir`:
```
vector-f8.mlir:4:8: error: result type must be different from operand type
  %0 = math.copysign %value, %sign : vector<3xf8E4M3FN>
       ^
vector-f8.mlir:4:8: note: see current operation: %6 = "spirv.Bitcast"(%1) : (vector<3xi8>) -> vector<3xi8>
```

For `vector-f16-no-float16.mlir`:
```
vector-f16-no-float16.mlir:4:8: error: 'spirv.Bitcast' op mismatch in result type bitwidth 48 and operand type bitwidth 96
  %0 = math.copysign %value, %sign : vector<3xf16>
       ^
vector-f16-no-float16.mlir:4:8: note: see current operation: %6 = "spirv.Bitcast"(%1) : (vector<3xf32>) -> vector<3xi16>
```

With `--verify-each=false`, `--convert-math-to-spirv` exits 0 on all three inputs, leaving three same-type `spirv.Bitcast` ops (`i8 -> i8` / `vector<3xi8> -> vector<3xi8>`) in the 8-bit float cases and three mismatched-width `spirv.Bitcast` ops (`vector<3xf32> -> vector<3xi16>` and `vector<3xi16> -> vector<3xf32>`) in the `f16` case.

Controls with matching native float capabilities (`f32` with `[Float16, Int16, Int8]`, `vector<3xf16>` with `[Float16, Int16, Int8]`, and the unmodified upstream `@copy_sign_vector` test with `[Float16, Int16]`) all convert cleanly with exit code 0.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `CopySignPattern MathToSPIRV`, `math.copysign spirv bitcast`, `"result type must be different from operand type"`, `spirv.Bitcast mismatch in result type bitwidth`, and checked recent commits to `mlir/lib/Conversion/MathToSPIRV/MathToSPIRV.cpp` on 2026-12-29; no report of this bug found.
- Related PRs:
  - PR #223517 (merged 2026-10-19) fixed a similar issue in `convert-arith-to-spirv` where patterns did not account for 8-bit floats converted to integer types.
  - PR #148811 introduced 8-bit float to integer type conversion in `SPIRVTypeConverter`.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`CopySignPattern::matchAndRewrite` computes the converted `type` from `getTypeConverter()->convertType(copySignOp.getType())`, but inspects the **unconverted** `copySignOp.getType()` to determine `floatType`, `bitwidth`, and `intType`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/MathToSPIRV/MathToSPIRV.cpp#L137-L153

It then unconditionally emits `spirv::BitcastOp` between `adaptor.getLhs()` / `adaptor.getRhs()` (which have the converted `type`) and `intType`, and back to `type`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/MathToSPIRV/MathToSPIRV.cpp#L175-L188

When the SPIR-V type converter maps 8-bit floats to `i8` (`SPIRVConversion.cpp:354-357`, `373-377`), `type` and `intType` are identical (`i8` or `vector<3xi8>`), violating `spirv::BitcastOp::verify`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/Transforms/SPIRVConversion.cpp#L350-L383
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/IR/CastOps.cpp#L117-L121

When `Float16` is absent, `SPIRVTypeConverter` emulates `f16` as `f32`, so `adaptor.getLhs()` has type `vector<3xf32>` (96 bits) while `intType` is `vector<3xi16>` (48 bits), violating the bitwidth check in `spirv::BitcastOp::verify`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/IR/CastOps.cpp#L162-L168

**Possible fix direction (not tried):**

Inspect the converted `type` (rather than `copySignOp.getType()`) to compute the bitwidth and decide whether `spirv::BitcastOp` is needed (skipping bitcasts when the converted element type is already an integer, and using the converted float width when widened), or return `notifyMatchFailure` if the converted type does not match the original float type.

</details>
