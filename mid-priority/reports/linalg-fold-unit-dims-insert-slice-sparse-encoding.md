> **Draft note (delete before filing).** Draft, not filed. F627, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: a registered pass (`--linalg-fold-unit-extent-dims`, default reshape strategy) aborts with an assertion on an unmodified valid function from an upstream test (`mlir/test/Dialect/Tensor/canonicalize.mlir`). Missing a real pipeline/producer that sends an encoded `tensor.insert_slice` to this pass.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][tensor][linalg] linalg-fold-unit-extent-dims asserts on tensor.insert_slice with sparse encoding (CollapseShapeOp::build keeps incompatible encoding)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

Caveats upfront:
- The input is an unmodified function from `mlir/test/Dialect/Tensor/canonicalize.mlir` (`@preserve_source_sparse_encoding_on_insert_slice_folding`), whose own `RUN` line runs `-canonicalize` rather than `--linalg-fold-unit-extent-dims`.
- All four levels of `#sparse_dense4_is` are `dense` (nominally sparse).
- `--sparsifier` does not include `--linalg-fold-unit-extent-dims`, and no real program or end-to-end compilation was found that hits this assertion.
- Only the default reshape strategy triggers the crash (`--pass-pipeline='builtin.module(linalg-fold-unit-extent-dims{use-rank-reducing-slices})'` exits 0), and removing `#sparse_dense4_is` exits 0.
- Only tested on an assertions-enabled build.
- Other patterns in `DropUnitDims.cpp` (`expandValue`, `collapseValue`, `DropPadUnitDims`) decline to rewrite encoded tensors rather than supporting them, so either declining to match or dropping an incompatible encoding would be expected.

`sparse-upstream.mlir`:
```mlir
#sparse_dense4_is = #sparse_tensor.encoding<{
    map = (d0, d1, d2, d3) -> (d0 : dense, d1 : dense, d2 : dense, d3 : dense)
}>
func.func @preserve_source_sparse_encoding_on_insert_slice_folding(
    %src: tensor<1x?x?x32xf16, #sparse_dense4_is>,
    %dst: tensor<1x1280x32x32xf16>) -> tensor<1x1280x32x32xf16> {
  %c16 = arith.constant 16 : index
  %sz1 = arith.constant 48 : index
  %ivC = arith.constant 0 : index
  %ivH = arith.constant 0 : index
  %r = tensor.insert_slice %src into %dst[0, %ivC, %ivH, 0] [1, %sz1, %c16, 32] [1, 1, 1, 1]
      : tensor<1x?x?x32xf16, #sparse_dense4_is> into tensor<1x1280x32x32xf16>
  return %r : tensor<1x1280x32x32xf16>
}
```

Command:
```console
$ mlir-opt sparse-upstream.mlir --linalg-fold-unit-extent-dims
```

Running `--pass-pipeline='builtin.module(canonicalize,linalg-fold-unit-extent-dims)'` hits the exact same assertion. Removing `, #sparse_dense4_is` or passing `linalg-fold-unit-extent-dims{use-rank-reducing-slices}` exits 0.

## Expected behaviour

Either `RankReducedInsertSliceOp` declines to match encoded source tensors (matching `expandValue`, `collapseValue`, and `DropPadUnitDims` in `DropUnitDims.cpp`), or `tensor::CollapseShapeOp::build` re-verifies `srcType.getEncoding()` against the collapsed shape and drops it when incompatible (matching `propagateEncoding` in `TensorOps.cpp`).

## Actual behaviour

The pass aborts with exit code 134:
```
<unknown>:0: error: dimension-rank mismatch between encoding and tensor shape: 4 != 3
StorageUniquerSupport.h:180: static ConcreteT mlir::detail::StorageUserBase<mlir::RankedTensorType, ...>::get(MLIRContext *, Args &&...): Assertion `succeeded( ConcreteT::verifyInvariants(getDefaultDiagnosticEmitFn(ctx), args...))' failed.
```

The assertion is reached from `RankReducedInsertSliceOp<mlir::tensor::InsertSliceOp>::matchAndRewrite` (`DropUnitDims.cpp:810`) -> `mlir::tensor::CollapseShapeOp::build` (`TensorOps.cpp:2091`).

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `RankReducedInsertSliceOp`, `"dimension-rank mismatch between encoding and tensor shape"` and checked commits to `DropUnitDims.cpp` and `TensorOps.cpp` on 2026-12-29; no report of this bug found.
- PR #173720 (merged 2025-12-31) modified `CollapseShapeOp::build` to attach `srcType.getEncoding()` to the collapsed type; reading its diff indicates it introduced this crash (not tested on an older commit).
- PR #80871 (open since 2024-02-06 as of 2026-12-29) re-verifies encodings in `inferCollapsedType` and drops them when incompatible; review discussion there mentions real cases where an encoding becomes invalid after rank reduction.
- PR #171796 (merged 2025-12-18) added encoding guards for `linalg.generic` unit-dim folding but did not update `RankReducedInsertSliceOp`.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`RankReducedInsertSliceOp` does not check `sourceType.getEncoding()` (unlike `expandValue`, `collapseValue`, and `DropPadUnitDims` at lines 255, 309, and 632 of the same file) and invokes the inferred-type `CollapseShapeOp::create` overload:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Linalg/Transforms/DropUnitDims.cpp#L786-L819

`CollapseShapeOp::build` computes `collapsedType` (rank 3, without encoding) and then unconditionally passes `srcType.getEncoding()` (rank 4 `#sparse_tensor.encoding`) to `RankedTensorType::get`, which fails `SparseTensorEncodingAttr::verifyEncoding` and trips the `StorageUniquerSupport` assertion:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Tensor/IR/TensorOps.cpp#L2085-L2098

The same file already has `propagateEncoding`, which checks `VerifiableTensorEncoding::verifyEncoding` and drops encodings that no longer hold on the new shape:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Tensor/IR/TensorOps.cpp#L55-L68

**Possible fix direction (not tried):**

Use `propagateEncoding(srcType.getEncoding(), collapsedType.getShape(), srcType.getElementType())` in `CollapseShapeOp::build` (which preserves opaque non-verifiable encodings as expected by `collapse-dim.mlir`, while dropping verifiable encodings whose rank invariant breaks), and/or guard `RankReducedInsertSliceOp` on `sourceType.getEncoding()` to match the other patterns in `DropUnitDims.cpp`.

</details>
