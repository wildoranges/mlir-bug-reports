> **Draft note (delete before filing).** Draft, not filed. F526, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: valid IR with ordinary vector types silently loses discardable attributes and non-default `kind` on custom printing (changing `--convert-vector-to-arm-sme` behavior), though CPU lowering ignores `kind` when `acc` is absent and no upstream pass was seen to emit a non-ADD `kind` or discardable attribute on an acc-less `vector.outerproduct`.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][vector] OuterProductOp::print omits attr-dict and kind when acc is absent

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`outerproduct.mlir`:
```mlir
func.func @outerproduct_no_acc_mul(%a: vector<2xf32>, %b: vector<3xf32>) -> vector<2x3xf32> {
  %0 = vector.outerproduct %a, %b {kind = #vector.kind<mul>, test.marker} : vector<2xf32>, vector<3xf32>
  return %0 : vector<2x3xf32>
}
```

Command:
```console
$ mlir-opt --split-input-file outerproduct.mlir
```

This is `@outerproduct_noacc` from `mlir/test/Dialect/Vector/vector-outerproduct-lowering-transforms.mlir` with `{kind = #vector.kind<mul>, test.marker}` added.

## Expected behaviour

Custom printing preserves discardable attributes (`test.marker`) and non-default `kind` (`#vector.kind<mul>`), matching `OuterProductOp::parse` (which unconditionally parses an optional attribute dictionary even without an accumulator, as in `mlir/test/Dialect/Vector/eliminate-masks.mlir`). When an accumulator operand `%c` is present, both `{kind = #vector.kind<mul>, test.marker}` round-trip identically.

## Actual behaviour

`mlir-opt` prints the operation without its attribute dictionary:

```mlir
module {
  func.func @outerproduct_no_acc_mul(%arg0: vector<2xf32>, %arg1: vector<3xf32>) -> vector<2x3xf32> {
    %0 = vector.outerproduct %arg0, %arg1 : vector<2xf32>, vector<3xf32>
    return %0 : vector<2x3xf32>
  }
}
```

Re-parsing the output in generic form drops `{test.marker}` and resets `kind` to `#vector.kind<add>`:

```diff
<     %0 = "vector.outerproduct"(%arg0, %arg1) <{kind = #vector.kind<mul>}> {test.marker} : (vector<2xf32>, vector<3xf32>) -> vector<2x3xf32>
---
>     %0 = "vector.outerproduct"(%arg0, %arg1) <{kind = #vector.kind<add>}> : (vector<2xf32>, vector<3xf32>) -> vector<2x3xf32>
```

While CPU lowering (`OuterProductOpLowering`) returns the elementwise product regardless of `kind` when `acc` is absent (verified with `--test-lower-to-llvm` and `mlir-runner`, where `[2, 3]` and `[4, 5, 6]` produce `( ( 8, 10, 12 ), ( 12, 15, 18 ) )` both before and after round-trip), passes that inspect `getKind()` change behavior after printing. For example, on `sme.mlir`:

```mlir
func.func @outerproduct_sme_mul(%a: vector<[4]xf32>, %b: vector<[4]xf32>) -> vector<[4]x[4]xf32> {
  %0 = vector.outerproduct %a, %b {kind = #vector.kind<mul>} : vector<[4]xf32>, vector<[4]xf32>
  return %0 : vector<[4]x[4]xf32>
}
```

- `mlir-opt sme.mlir --convert-vector-to-arm-sme` leaves `%0 = vector.outerproduct %arg0, %arg1 : vector<[4]xf32>, vector<[4]xf32>` unconverted because `VectorOuterProductToArmSMELowering` rejects `kind != ADD`.
- `mlir-opt --split-input-file sme.mlir | mlir-opt --convert-vector-to-arm-sme` lowers it to `%0 = arm_sme.outerproduct %arg0, %arg1 : vector<[4]xf32>, vector<[4]xf32>` because printing reset `kind` to `add`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `"OuterProductOp::print"`, `"vector.outerproduct" printOptionalAttrDict OR attr-dict OR discardable`, `"vector.outerproduct" kind acc`, `OuterProductOp getAcc print`, and `OuterProductOp print` on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`OuterProductOp::print` puts `printOptionalAttrDict` (which prints both discardable attributes and `kind`) inside `if (getAcc())`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/IR/VectorOps.cpp#L4475-L4485

`OuterProductOp::parse` parses the optional attribute dictionary unconditionally and fills in `CombiningKind::ADD` when `kind` is omitted:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/IR/VectorOps.cpp#L4490-L4494
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/IR/VectorOps.cpp#L4526-L4531

In `VectorOuterProductToArmSMELowering`, `getKind() != CombiningKind::ADD` is checked regardless of whether `acc` is present, whereas `createContractArithOp` returns `mul` directly when `!acc`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/VectorToArmSME/VectorToArmSME.cpp#L401-L405
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/LowerVectorContract.cpp#L177-L180

**Possible fix direction (not tried):**

Move the attribute printing outside `if (getAcc())` so discardable attributes are always printed, and include `kind` whenever `getAcc()` is present or `getKind() != getDefaultKind()` (or always, updating existing tests that omit `{kind = #vector.kind<add>}` when `acc` is absent).

</details>
