> **Draft note (delete before filing).** Draft, not filed. F608, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: a registered pass (`arith-expand` with `include-f4e2m1=true`, whose pattern set IREE also populates directly in ROCDL and SPIR-V lowering) emits verifier-invalid `arith.truncf f32 to f64` on a valid `arith.extf` from `f4E2M1FN` to `f64`.
> Caveats: `include-f4e2m1` is off by default and no upstream pipeline enables it; no real producer of `f4E2M1FN -> f64` was found; and **open draft PR #236002** (opened 2026-10-27, still open as of 2026-12-29) replaces the hand-written narrow-float converters with a generic expansion, which would remove `F4E2M1ExtFOpConverter` once merged—check #236002 before filing.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][Arith] arith-expand with include-f4e2m1 emits invalid arith.truncf from f32 to f64 for arith.extf f4E2M1FN to f64

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

Caveats up front:
- The `include-f4e2m1` option of `arith-expand` is off by default, and no upstream pipeline enables it (`GPUToXeVMPipeline` explicitly leaves F4E2M1 disabled; IREE populates `populateExpandF4E2M1Patterns` directly in `ConvertToROCDL` and `ConvertToSPIRV`, though no real program producing `f4E2M1FN -> f64` was found).
- The reproducer is modified from `@extf_f4E2M1FN_to_f32` in `mlir/test/Dialect/Arith/expand-ops.mlir` by changing the result type from `f32` to `f64`.
- Open draft PR #236002 (still open as of 2026-12-29) proposes replacing `F4E2M1ExtFOpConverter` and the other narrow-float converters with a generic engine.
- The failure is a clean verifier error (exit 1), not a crash or silent wrong value.

`f64.mlir`:
```mlir
func.func @extf_f4E2M1FN_to_f64(%arg0 : f4E2M1FN) -> f64 {
    %0 = arith.extf %arg0 : f4E2M1FN to f64
    return %0 : f64
}
```

Command:
```console
$ mlir-opt f64.mlir --pass-pipeline='builtin.module(arith-expand{include-f4e2m1=true})'
```

## Expected behaviour

`arith.extf` permits any strictly wider floating-point destination type, including `f64`. After synthesizing the intermediate `f32` value, `F4E2M1ExtFOpConverter` should emit `arith.extf` from `f32` to `f64` when the destination type is wider than `f32` (as the `f8E5M2` and `f8E4M3FN` converters in the same file do), or decline to match.

## Actual behaviour

```
f64.mlir:2:10: error: 'arith.truncf' op operand type 'f32' and result type 'f64' are cast incompatible
    %0 = arith.extf %arg0 : f4E2M1FN to f64
         ^
f64.mlir:2:10: note: see current operation: %27 = "arith.truncf"(%26) : (f32) -> f64
```

With `--verify-each=false`, the pass exits 0 and emits `%27 = "arith.truncf"(%26) : (f32) -> f64`. With default `--arith-expand` (without `include-f4e2m1=true`), the input passes through unchanged with exit code 0. The unmodified upstream test `@extf_f4E2M1FN_to_f32` exits 0 with `include-f4e2m1=true`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `F4E2M1ExtFOpConverter`, `f4E2M1FN extf f64`, `arith-expand include-f4e2m1`, `"are cast incompatible" arith.truncf arith-expand`, and checked recent commits to `mlir/lib/Dialect/Arith/Transforms/ExpandOps.cpp` on 2026-12-29; no issue reporting this bug was found.
- Related PRs:
  - PR #236002 (opened 2026-10-27, open): replaces narrow-float `truncf`/`extf` converters with a generic engine (would replace `F4E2M1ExtFOpConverter` if merged).
  - PR #236483 (opened 2026-10-28, open): adds the generic `extf` expansion for seven new narrow formats while leaving existing expansions unchanged.
  - PR #230976 (opened 2026-10-11, open): fixes an analogous cast-incompatible bug in `f8E5M2` `extf`/`truncf` expansion for `bf16`.
  - PR #255651 (merged 2026-12-28): fixed rounding and sign handling in `F4E2M1TruncFOpConverter`; it did not change `F4E2M1ExtFOpConverter`.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`F4E2M1ExtFOpConverter::matchAndRewrite` constructs the expanded value in `f32`, then unconditionally emits `arith::TruncFOp` for any non-`f32` destination element type, assuming the destination is narrower than `f32`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Arith/Transforms/ExpandOps.cpp#L368-L373

By code inspection (not run in this report), `F4E2M1TruncFOpConverter` has the symmetric assumption for its source type, unconditionally emitting `arith::ExtFOp` to `f32` whenever `operandETy` is not `f32` (which is invalid for `f64` inputs):

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Arith/Transforms/ExpandOps.cpp#L535-L540

And `ScalingExtFOpConverter` emits `arith::ExtFOp` directly to `resultTy`, which can produce an `f4E2M1FN -> f64` `arith.extf` when `resultTy` is `f64`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Arith/Transforms/ExpandOps.cpp#L947-L953

**Possible fix direction (not tried):**

Compare `resultETy.getIntOrFloatBitWidth()` against 32: emit `arith::TruncFOp` when narrower than `f32`, `arith::ExtFOp` when wider than `f32` (and symmetrically check operand bitwidth in `F4E2M1TruncFOpConverter`), or let PR #236002 replace both converters.

</details>
