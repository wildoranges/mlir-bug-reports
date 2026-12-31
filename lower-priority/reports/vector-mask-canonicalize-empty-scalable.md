> **Draft note (delete before filing).** **Wait for PR #254646 before filing.** Draft, not filed. F633, lower priority.
> Open PR #254646 (opened 2026-12-20, still open on 2026-12-29) changes `MaskOp::verify()` to require `passthru` to match the mask shape (including scalable flags), which will cause the verifier to reject this reproducer once merged. However, reading PR #254646's diff shows it does not update `CanonializeEmptyMaskOp`, so an empty `vector.mask` whose `passthru` matches the scalable mask (`vector<[8]xf32>`) while the result is fixed (`vector<8xf32>`) would still pass verification and hit the same missing check.
> Lower: pending PR #254646, no producer was found emitting an empty `vector.mask` with mismatched mask/result scalability, mixing a scalable mask with a fixed result is semantically questionable (and `vector.mask` docs have a TODO to forbid empty `vector.mask`), and the symptom is a verifier error rather than a crash or wrong result.
> The text was drafted with AI; read it and re-run the commands before filing (and re-check after PR #254646 is resolved).

# [fuzzer-found][mlir][vector] CanonializeEmptyMaskOp ignores scalable dimensions and rewrites empty vector.mask to invalid arith.select

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`mask.mlir`:
```mlir
func.func @empty_vector_mask_with_passthru(%a: vector<8xf32>, %mask: vector<[8]xi1>, %passthru: vector<8xf32>) -> vector<8xf32> {
  %0 = vector.mask %mask, %passthru { vector.yield %a : vector<8xf32> } : vector<[8]xi1> -> vector<8xf32>
  return %0 : vector<8xf32>
}
```

Commands:
```console
$ mlir-opt mask.mlir --canonicalize
$ mlir-opt mask.mlir --pass-pipeline='builtin.module(func.func(lower-vector-mask))'
```

This is `@empty_vector_mask_with_passthru` from `mlir/test/Dialect/Vector/canonicalize.mlir` with only the mask type changed from `vector<8xi1>` to `vector<[8]xi1>`.

Caveats:
- No upstream or downstream producer was found that creates an empty `vector.mask` whose mask and result differ in scalability.
- Mixing a scalable mask (`vector<[8]xi1>`) with a fixed-width result (`vector<8xf32>`) has no clear semantics (`vector.mask` docs state the mask holds a bit per vector lane and include a TODO to consider forbidding empty `vector.mask`), though `MaskOp::verify()` currently accepts empty masks without checking shapes and `canonicalize.mlir` explicitly tests leaving mismatched empty masks unchanged (`@no_fold_empty_mask_scalar_result_with_passthru`).
- Open PR #254646 adds a verifier check requiring `passthru` to match the mask shape (including scalability) even for empty `vector.mask`, which will reject this reproducer once merged; however, per PR #254646's diff, it does not update `CanonializeEmptyMaskOp`, so an empty `vector.mask` with `passthru` of type `vector<[8]xf32>` and result `vector<8xf32>` would still pass the updated verifier and trigger the same pattern (inferred from reading the PR diff, not run).

## Expected behaviour

`CanonializeEmptyMaskOp` should bail out and leave the `vector.mask` unchanged when the mask and result differ in scalable dimensions—just as it already bails out when the result is a scalar or differs in static shape (as tested by `@no_fold_empty_mask_scalar_result_with_passthru` in `mlir/test/Dialect/Vector/canonicalize.mlir`). Alternatively, `MaskOp::verify()` should reject empty `vector.mask` operations whose mask and result shapes/scalability do not match.

With a fixed-width mask (`vector<8xi1>`, the original upstream test), both commands rewrite the op to `arith.select` and exit 0.

## Actual behaviour

Both `--canonicalize` and `--lower-vector-mask` succeed in the rewrite and fail post-pass verification (exit 1):
```
mask.mlir:2:8: error: 'arith.select' op all non-scalar operands/results must have the same shape and base type
  %0 = vector.mask %mask, %passthru { vector.yield %a : vector<8xf32> } : vector<[8]xi1> -> vector<8xf32>
       ^
mask.mlir:2:8: note: see current operation: %0 = "arith.select"(%arg1, %arg0, %arg2) : (vector<[8]xi1>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
```

With `--canonicalize --verify-each=false`, `mlir-opt` exits 0 and emits the invalid `"arith.select"(%arg1, %arg0, %arg2) : (vector<[8]xi1>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>`.

IREE's `iree-codegen-generic-vectorization` pass (checked with `iree-opt` of IREE `d7527a5cff72`), which registers `MaskOp::getCanonicalizationPatterns`, fails with the same error.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Related PRs:
  - PR #140976 (merged 2025-05-23) introduced `CanonializeEmptyMaskOp`.
  - PR #183781 (merged 2026-02-27, fixing #177833) added the `getShape()` guard for scalar results and mismatched static shapes.
  - PR #254646 (open, opened 2026-12-20, part of #254083) tightens `MaskOp::verify()` so `passthru` must match the mask shape (including scalability) even for empty masks, but does not touch `CanonializeEmptyMaskOp`.
- Deduplication check: searched `llvm/llvm-project` issues and PRs for `CanonializeEmptyMaskOp` and checked commits to `mlir/lib/Dialect/Vector/IR/VectorOps.cpp` since 2026-12-20 on 2026-12-29; no report of the missing scalable-dimension check in `CanonializeEmptyMaskOp` found.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`MaskOp::verify()` returns early for empty `vector.mask` operations without checking mask/result shape compatibility:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/IR/VectorOps.cpp#L8371-L8373

`CanonializeEmptyMaskOp::matchAndRewrite` guards against creating an invalid `arith.select`, but compares only `getShape()` and ignores `getScalableDims()`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/IR/VectorOps.cpp#L8509-L8529

Because `getShape()` returns `{8}` for both `vector<[8]xi1>` and `vector<8xf32>`, the guard passes and emits an `arith.select` that fails elementwise verification. `lower-vector-mask` registers the same canonicalization patterns:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/LowerVectorMask.cpp#L284

**Possible fix direction (not tried):**

Also check `vecResultType.getScalableDims() != maskType.getScalableDims()` (and, after PR #254646, verify `passthru` matches the result type too) at `VectorOps.cpp:8516`, or reject mismatched shapes/scalability on empty `vector.mask` in `MaskOp::verify()`.

</details>
