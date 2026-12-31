> **Draft note (delete before filing).** Draft, not filed. F543, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `convert-shape-to-std` emits invalid IR on valid `shape` ops (and IREE's StableHLO input pipeline runs it and hits the same error on `shape.dim` of `tensor<f32>`), while no existing upstream pass was found that produces `shape.dim` or `shape.get_extent(shape.shape_of)` on 0-D tensors, memrefs, or vectors.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][Shape] convert-shape-to-std emits invalid tensor.dim for 0-D tensor, memref, or vector

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`zero-d-tensor.mlir`:
```mlir
func.func @get_extent_shape_of(%arg : tensor<f32>, %idx : index) -> index {
  %shape = shape.shape_of %arg : tensor<f32> -> tensor<?xindex>
  %result = shape.get_extent %shape, %idx : tensor<?xindex>, index -> index
  return %result : index
}
```

Command:
```console
$ mlir-opt zero-d-tensor.mlir --convert-shape-to-std
```

This is `@get_extent_shape_of` from `mlir/test/Conversion/ShapeToStandard/shape-to-standard.mlir` with only the argument type changed from `tensor<2x3xf32>` to `tensor<f32>`. A single `shape.dim %arg, %idx : tensor<f32>, index -> index` fails the same way because `DimOpConverter` lowers it to `shape.get_extent(shape.shape_of(%arg), %idx)`.

## Expected behaviour

`convert-shape-to-std` produces valid IR: `ShapeOfOpConversion` already lowers `shape.shape_of` on `tensor<f32>` to `tensor.from_elements : tensor<0xindex>` plus `tensor.cast`, and `GetExtentOpConverter` can fall back to `tensor.extract` on the extent tensor instead of creating `tensor.dim` on a 0-D tensor. With `tensor<2x3xf32>` or `tensor<*xf32>`, the pass succeeds.

## Actual behaviour

```
zero-d-tensor.mlir:3:13: error: 'tensor.dim' op operand #0 must be non-0-ranked or unranked tensor, but got 'tensor<f32>'
  %result = shape.get_extent %shape, %idx : tensor<?xindex>, index -> index
            ^
zero-d-tensor.mlir:3:13: note: see current operation: %2 = "tensor.dim"(%arg0, %arg1) : (tensor<f32>, index) -> index
```

With `--verify-each=false`, the pass exits 0 and leaves `"tensor.dim"(%arg0, %arg1) : (tensor<f32>, index) -> index` in the output. The same shortcut in `GetExtentOpConverter` also emits `"tensor.dim"` on `memref` and `vector` operands (in addition to `ShapeOfOpConversion` emitting `tensor.rank` / `tensor.dim` on non-tensors).

IREE's StableHLO input pipeline (`iree-stablehlo-input-transformation-pipeline`, tested with `iree-opt` at IREE `d7527a5cff72`) runs `convert-shape-to-std` and fails with the same `'tensor.dim'` verifier error on `shape.dim %arg, %idx : tensor<f32>, index -> index`, while the same function with `tensor<2x3xf32>` succeeds.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `GetExtentOpConverter`, `convert-shape-to-std tensor.dim`, `shape.get_extent shape.shape_of`, `"non-0-ranked" shape`, and `ShapeToStandard memref` on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`GetExtentOpConverter::matchAndRewrite` checks only `isa<ShapedType>(shapeOfOp.getArg().getType())` before creating `tensor::DimOp`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/ShapeToStandard/ShapeToStandard.cpp#L364-L375

`tensor.dim` requires `AnyNon0RankedOrUnrankedTensor`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/Tensor/IR/TensorOps.td#L230-L232

`DimOpConverter` directly above rewrites `shape.dim` into `shape.get_extent(shape.shape_of(...))`, so `shape.dim` on `tensor<f32>` reaches the same line:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/ShapeToStandard/ShapeToStandard.cpp#L334-L343

**Possible fix direction (not tried):**

Guard the `tensor::DimOp` shortcut at line 365 so it only triggers when `shapeOfOp.getArg().getType()` is an `UnrankedTensorType` or a `RankedTensorType` with `getRank() > 0`, letting 0-D tensors fall through to `tensor::ExtractOp` at line 372 (and avoiding invalid `tensor.dim` on memrefs and vectors).

</details>
