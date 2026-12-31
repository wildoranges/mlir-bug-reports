> **Draft note (delete before filing).** Draft, not filed. F553, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `arm-sme-vector-legalization` emits verifier-rejected IR on valid input, and IREE's ArmSME lowering pipeline runs the pass and generates the triggering `vector.extract` itself from a 4-D masked `vector.contract`. The 4-D `vector.create_mask` with two scalable dimensions comes from the hand-written input rather than a full end-to-end compile; that decides the tier.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][ArmSME] arm-sme-vector-legalization emits invalid vector.create_mask when folding extract from rank >= 4 mask

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`rank4-create-mask.mlir`:
```mlir
func.func @extract_from_vector_create_mask_non_constant_dim(
    %dim0: index, %dim1: index, %dim2: index, %dim3: index) -> vector<2x[4]x[4]xi1> {
  %mask = vector.create_mask %dim0, %dim1, %dim2, %dim3 : vector<4x2x[4]x[4]xi1>
  %extract = vector.extract %mask[2] : vector<2x[4]x[4]xi1> from vector<4x2x[4]x[4]xi1>
  return %extract : vector<2x[4]x[4]xi1>
}
```

Command:
```console
$ mlir-opt rank4-create-mask.mlir --arm-sme-vector-legalization
```

This is `@extract_from_vector_create_mask_non_constant_dim` from `mlir/test/Dialect/ArmSME/vector-legalization.mlir` with one extra leading fixed dimension (`2`) and its corresponding mask operand.

## Expected behaviour

Either the pattern rejects the rank-3 extracted mask (since the rewrite only targets 2-D SME-like masks), or it forwards all remaining mask operands so the emitted `vector.create_mask` verifies. With the unmodified 3-D mask (`vector<4x[4]x[4]xi1>` -> `vector<[4]x[4]xi1>`), the pass succeeds and folds the extract into a 2-D `vector.create_mask`.

## Actual behaviour

```
rank4-create-mask.mlir:4:14: error: 'vector.create_mask' op must specify an operand for each result vector dimension
  %extract = vector.extract %mask[2] : vector<2x[4]x[4]xi1> from vector<4x2x[4]x[4]xi1>
             ^
rank4-create-mask.mlir:4:14: note: see current operation: %4 = "vector.create_mask"(%3, %arg2) : (index, index) -> vector<2x[4]x[4]xi1>
```

Running with `--verify-each=false` exits 0 and leaves the malformed 2-operand `vector.create_mask` for a 3-D vector type in the IR.

The same error is also reached when `--convert-vector-to-scf='full-unroll=true target-rank=3'` unrolls a 4-D masked `vector.transfer_write` (`vector<4x2x[4]x[4]xf32>`) into `vector.extract` ops before `--arm-sme-vector-legalization`, and in IREE's `--iree-codegen-llvmcpu-lowering-pipeline=enable-arm-sme` (`iree-opt` at IREE `d7527a5cff72`) on a hand-written 4-D masked `vector.contract` (`vector<2x[4]x[4]x2xi1>`), where `LLVMCPUVirtualVectorLoweringPass` emits the `vector.extract` before `VectorLegalization` fails (a 3-D masked `vector.contract` control succeeds through the same pipeline).

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `FoldExtractFromVectorOfSMELikeCreateMasks`, `"arm-sme-vector-legalization" create_mask`, `"must specify an operand for each result vector dimension" ArmSME`, `"VectorLegalization" "create_mask" rank OR extract`, and `"arm-sme-vector-legalization" "vector.create_mask"` on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`FoldExtractFromVectorOfSMELikeCreateMasks::matchAndRewrite` checks only that `extractedMaskType` has two scalable dimensions, without verifying that its rank is 2:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/ArmSME/Transforms/VectorLegalization.cpp#L583-L586

It then unconditionally creates a replacement `vector.create_mask` with only two operands:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/ArmSME/Transforms/VectorLegalization.cpp#L609-L611

For any rank >= 4 `vector.create_mask` with two scalable dimensions (such as `vector<4x2x[4]x[4]xi1>` or `vector<4x[4]x[4]x1xi1>`), the extracted mask has rank >= 3, so the emitted 2-operand `vector.create_mask` fails `CreateMaskOp::verify`.

**Possible fix direction (not tried):**

Require `extractedMaskType.getRank() == 2` alongside `numScalable == 2`, or forward all remaining operands from `createMaskOp.getOperands().drop_front(2)` (not just operand 2) when building the replacement `vector.create_mask`.

</details>
