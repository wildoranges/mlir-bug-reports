> **Draft note (delete before filing).** F246, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> Criterion b is met: an upstream pass produces the trigger, on an upstream test with one changed constant.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][vector] ExtractOpFromCreateMask treats a scalable mask dimension as fixed (masked-off rows are written after -arm-sme-vector-legalization -canonicalize)

## LLVM version and environment

- Commit: `4c1d8c919dca9542fa703245445f8c8523a44d61` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`store.mlir` is the upstream test `@transfer_write_f32_scalable_8x8_masked` of `mlir/test/Dialect/ArmSME/vector-legalization.mlir`; only the first mask bound was changed, from `%dim0` to the constant 8:
```mlir
func.func @transfer_write_f32_scalable_8x8_masked(%dest: memref<?x?xf32>, %dim0: index, %dim1: index, %vec: vector<[8]x[8]xf32>)
{
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %mask = vector.create_mask %c8, %dim1 : vector<[8]x[8]xi1>
  vector.mask %mask { vector.transfer_write %vec, %dest[%c0, %c0] {in_bounds = [true, true]} : vector<[8]x[8]xf32>, memref<?x?xf32> } : vector<[8]x[8]xi1>
  return
}
```

`extract.mlir`, the fold alone (from `mlir/test/Dialect/Vector/canonicalize.mlir`, with one mask dimension made scalable):
```mlir
func.func @extract_from_create_mask_dynamic_position(%dim0: index, %index: index) -> vector<6xi1> {
  %c4 = arith.constant 4 : index
  %c3 = arith.constant 3 : index
  %mask = vector.create_mask %c3, %c4, %dim0 : vector<4x[4]x6xi1>
  %extract = vector.extract %mask[2, %index] : vector<6xi1> from vector<4x[4]x6xi1>
  return %extract : vector<6xi1>
}
```

Commands (the first is the RUN line of the ArmSME test):
```console
$ mlir-opt store.mlir -arm-sme-vector-legalization -cse -canonicalize
$ mlir-opt extract.mlir -canonicalize
```

I ran the commands shown here and below on the commit above.

## Expected behaviour

The mask allows writes to the first 8 rows. The vector has `8 * vscale` rows, so for `vscale` = 2 rows 8 to 15 must not be written.

## Actual behaviour

`-arm-sme-vector-legalization` extracts one mask row per iteration, which is right. `-canonicalize` then replaces each row by a mask that no longer depends on the row, so the bound 8 is gone and every row is written:

```console
$ mlir-opt store.mlir -arm-sme-vector-legalization -cse
# (excerpt of the output)
    %0 = vector.create_mask %c8, %arg2 : vector<[8]x[8]xi1>
      %4 = vector.extract %0[%1] : vector<[8]xi1> from vector<[8]x[8]xi1>
      %12 = vector.extract %0[%10] : vector<[8]xi1> from vector<[8]x[8]xi1>
$ mlir-opt store.mlir -arm-sme-vector-legalization -cse -canonicalize
# (excerpt of the output)
  func.func @transfer_write_f32_scalable_8x8_masked(%arg0: memref<?x?xf32>, %arg1: index, %arg2: index, %arg3: vector<[4]x[4]xf32>, %arg4: vector<[4]x ...
      %0 = vector.create_mask %arg2 : vector<[8]xi1>
      vector.transfer_write %2, %arg0[%arg7, %c0], %1 {in_bounds = [true]} : vector<[4]xf32>, memref<?x?xf32>
      vector.transfer_write %4, %arg0[%arg7, %c4_vscale], %3 {in_bounds = [true]} : vector<[4]xf32>, memref<?x?xf32>
      %6 = vector.create_mask %arg2 : vector<[8]xi1>
      vector.transfer_write %8, %arg0[%5, %c0], %7 {in_bounds = [true]} : vector<[4]xf32>, memref<?x?xf32>
      vector.transfer_write %10, %arg0[%5, %c4_vscale], %9 {in_bounds = [true]} : vector<[4]xf32>, memref<?x?xf32>
```

The same happens in the full lowering `-test-lower-to-arm-sme`: the output has no `arm_sve.psel`, which selects the row mask. The unmodified upstream function keeps two.

```console
$ mlir-opt extract.mlir -canonicalize
# (excerpt of the output)
  func.func @extract_from_create_mask_dynamic_position(%arg0: index, %arg1: index) -> vector<6xi1> {
    %0 = vector.create_mask %arg0 : vector<6xi1>
    return %0 : vector<6xi1>
```

I read this from the IR; I have not run it on SVE or SME.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ExtractOpFromCreateMask`, `vector.extract vector.create_mask scalable`, `arm-sme-vector-legalization mask`, `create_mask constant bound scalable` on 2026-12-22; no issue found, but one closed PR (below).
- PR #253692 (2026-12-17) proposed a fix for the same fold. Its author closed it within an hour, without review or explanation, and there is no issue. The ArmSME example above, where two upstream passes write outside the mask, is not in that PR.
- PR #254703 (open) makes the linalg vectorizer mask static dimensions vectorized with scalable sizes. From its description, this would make constant bounds on scalable dimensions more common.

## AI Declaration

This testcase was generated by an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

For a dynamic position, the fold compares the constant bound with `getDimSize`, which is the size for `vscale` = 1. A bound of 8 on a `[8]` dimension is therefore taken for all-true:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/Vector/IR/VectorOps.cpp#L2451-L2464

`CreateMaskFolder` in the same file treats scalable dimensions separately and only accepts a multiple of `vscale` as all-true.

**Possible fix direction (hypothesis):**

Set `containsUnknownDims` when the dimension is scalable and the position is dynamic.

</details>
