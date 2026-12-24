> **Draft note (delete before filing).** F264, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High because the same bug in the `arith.extf` pattern next to it was fixed upstream (PR #126102), and the branch for 0-D vectors can never work. Nothing was found that produces a 0-D `arith.truncf`: the upstream vectorizer uses scalars for rank-0 linalg ops, and three small programs compiled with IREE for `gfx942` had none.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][AMDGPU] convert-arith-to-amdgpu asserts on arith.truncf of 0-D vectors (to 8-bit floats and to f16)

## LLVM version and environment

- Commit: `4c1d8c919dca9542fa703245445f8c8523a44d61` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`f8.mlir` is `@vector_trunc_short` from `mlir/test/Conversion/ArithToAMDGPU/8-bit-floats.mlir` with 0-D vectors:
```mlir
func.func @vector_trunc_short(%v: vector<f64>) -> vector<f8E5M2FNUZ> {
  %w = arith.truncf %v : vector<f64> to vector<f8E5M2FNUZ>
  return %w : vector<f8E5M2FNUZ>
}
```

`f16.mlir`:
```mlir
func.func @f(%v: vector<f32>) -> vector<f16> {
  %w = arith.truncf %v : vector<f32> to vector<f16>
  return %w : vector<f16>
}
```

Commands:
```console
$ mlir-opt f8.mlir --convert-arith-to-amdgpu=arch=amdgpu9.42-amd-amdhsa
$ mlir-opt f16.mlir --convert-arith-to-amdgpu="arch=amdgpu9.42-amd-amdhsa allow-packed-f16-round-to-zero=true"
```

Both inputs verify. I ran the commands shown here and below on the commit above.

## Expected behaviour

The first pattern has a branch for 0-D vectors, so `f8.mlir` should be converted, as `arith.extf` of a 0-D vector is (`@vector_zero_d` in the same test file). The second pattern should convert the op or fail to match.

## Actual behaviour

```console
$ mlir-opt f8.mlir --convert-arith-to-amdgpu=arch=amdgpu9.42-amd-amdhsa
mlir-opt: llvm/include/llvm/Support/Casting.h:561: decltype(auto) llvm::cast(const From &) [To = mlir::detail::TypedValue<mlir::VectorType>, From = mlir::OpResult]: Assertion `isa<To>(Val) && "cast<Ty>() argument of incompatible type!"' failed.
$ mlir-opt f16.mlir --convert-arith-to-amdgpu="arch=amdgpu9.42-amd-amdhsa allow-packed-f16-round-to-zero=true"
mlir-opt: mlir/lib/Dialect/Vector/IR/VectorOps.cpp:1718: (anonymous namespace)::ExtractFromInsertTransposeChainState::ExtractFromInsertTransposeChainState(ExtractOp): Assertion `vectorRank >= extractedRank && "Extracted position overflow"' failed.
```

The first assertion also fails for `f8E5M2` with `amdgpu9.50-amd-amdhsa` and `amdgpu12.00-amd-amdhsa`, and with `saturate-fp8-truncf`. With `vector<2x...>` both inputs are converted.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `convert-arith-to-amdgpu`, `TruncfToFloat16RewritePattern`, `ArithToAMDGPU 0-D`, `TruncFToFloat8RewritePattern` on 2026-12-22; no report of this bug found.
- PR #126102 (2025-02) fixed the same bug in the `arith.extf` pattern ("For 0d vector type the rewrite crashes").
- Same pass, other ops: #252335 (0-D `arith.scaling_extf`, open). Its fix, PR #252592 (open), handles `arith.scaling_extf` and `arith.scaling_truncf`, not `arith.truncf`.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

In the 0-D branch, the destination of the `vector.insert` is a scalar constant, but the op needs a vector:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Conversion/ArithToAMDGPU/ArithToAMDGPU.cpp#L296-L306

The f16 pattern only flattens vectors of rank greater than 1, and then extracts element 0 of the 0-D vector.

**Possible fix direction (hypothesis):**

Broadcast the constant to a 0-D vector before the insertion, as the `arith.extf` pattern does since PR #126102. Handle rank 0 in the f16 pattern in the same way. The comments "No 0-D test because arith.truncf hasn't been extended to support it" in the upstream tests are out of date.

</details>
