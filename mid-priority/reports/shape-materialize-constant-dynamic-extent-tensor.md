> **Draft note (delete before filing).** Draft, not filed. F559, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `--canonicalize` emits verifier-invalid IR on valid `shape` operations returning `tensor<?xindex>` (a dynamic extent tensor), and the same failure reproduces in `iree-opt` and `onnx-mlir-opt`, though no end-to-end pipeline was found in which the invalid `shape.const_shape` survives to pass verification.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][shape] ShapeDialect::materializeConstant produces invalid shape.const_shape for dynamic extent tensor results

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`to-extent-tensor-dynamic.mlir`:
```mlir
func.func @to_extent_tensor_dynamic() -> tensor<?xindex> {
  %cs = shape.const_shape [0, 1] : !shape.shape
  %0 = shape.to_extent_tensor %cs : !shape.shape -> tensor<?xindex>
  return %0 : tensor<?xindex>
}
```

Command:
```console
$ mlir-opt to-extent-tensor-dynamic.mlir --canonicalize
```

This is `@f` from `mlir/test/Dialect/Shape/canonicalize.mlir` with the return type changed from `tensor<2xindex>` to the dynamic extent tensor `tensor<?xindex>`.

The same error occurs when `--canonicalize` folds `shape.broadcast`, `shape.concat`, `shape.split_at`, or `shape.any` with constant shape operands and a `tensor<?xindex>` result type.

## Expected behaviour

`--canonicalize` succeeds and produces valid IR: either leaving the operation unfolded (because `shape.const_shape` only allows a static extent tensor type or `!shape.shape`), or folding to a static `shape.const_shape [0, 1] : tensor<2xindex>` followed by `tensor.cast` to `tensor<?xindex>` (as `ShapeOfOpToConstShapeOp` does).

## Actual behaviour

```
to-extent-tensor-dynamic.mlir:3:8: error: 'shape.const_shape' op inferred type(s) 'tensor<2xindex>' are incompatible with return type(s) of operation 'tensor<?xindex>'
  %0 = shape.to_extent_tensor %cs : !shape.shape -> tensor<?xindex>
       ^
to-extent-tensor-dynamic.mlir:3:8: error: 'shape.const_shape' op failed to infer returned types
  %0 = shape.to_extent_tensor %cs : !shape.shape -> tensor<?xindex>
       ^
to-extent-tensor-dynamic.mlir:3:8: note: see current operation: %0 = "shape.const_shape"() <{shape = dense<[0, 1]> : tensor<2xindex>}> : () -> tensor<?xindex>
```

With `--verify-each=false`, `mlir-opt` exits 0 and emits the invalid `shape.const_shape` op with result type `tensor<?xindex>`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Closest prior PR: #74438 (merged 2023-12-06, `[mlir][shape] Turn ShapeOfOp folding into canonicalization pattern`), which encountered the same invalid `shape.const_shape : () -> tensor<?xindex>` for `shape.shape_of`, but only replaced `ShapeOfOp::fold` with a canonicalization pattern without guarding `ShapeDialect::materializeConstant`.
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ShapeDialect::materializeConstant`, `"shape.const_shape" "incompatible with return type"`, `"shape.to_extent_tensor" canonicalize`, `ToExtentTensorOp fold`, `"shape.const_shape" "tensor<?xindex>"`, and `const_shape "inferred type" shape` on 2026-12-29; no open issue or fix for `materializeConstant` or these five ops found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`ToExtentTensorOp::fold` (and similarly `BroadcastOp::fold`, `ConcatOp::fold`, `SplitAtOp::fold`, and `AnyOp::fold`) returns a `DenseIntElementsAttr` with static type `tensor<N x index>`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Shape/IR/Shape.cpp#L1950-L1964

`OperationFolder` passes that attribute and the op's result type (`tensor<?xindex>`) to `ShapeDialect::materializeConstant`, which checks `isExtentTensorType(type)` (true for any 1D `index` tensor, including `tensor<?xindex>`) and unconditionally creates a `ConstShapeOp` with `type`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Shape/IR/Shape.cpp#L139-L148

However, `ConstShapeOp::inferReturnTypes` always infers a static `tensor<N x index>`, and `ConstShapeOp::isCompatibleReturnTypes` requires exact equality whenever neither side is `!shape.shape`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Shape/IR/Shape.cpp#L936-L958

**Possible fix direction (not tried):**

In `ShapeDialect::materializeConstant`, when `type` is an extent tensor, check that `value` is a `DenseIntElementsAttr` whose type equals `type` before creating `ConstShapeOp`, and return `nullptr` otherwise (matching `arith::ConstantOp::materialize`). If folding dynamic `tensor<?xindex>` results is still desired, canonicalization patterns can materialize a static `shape.const_shape` followed by `tensor.cast`, as `ShapeOfOpToConstShapeOp` already does.

</details>
