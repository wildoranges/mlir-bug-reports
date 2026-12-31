> **Draft note (delete before filing).** For iree-org/iree, not llvm-project. F652. Not filed.
> Lower priority: an out-of-bounds `tensor.dim` index is UB per the op docs, no real program or pass produces it, pass-alone only (no end-to-end compile), and only tested on an assertions build. Strictly framed as "should leave the op unchanged like upstream `mlir-opt --canonicalize`, not assert". Note: this is a second missing check on the exact same line (`FlowOpFolders.cpp:595`) as `F288` (`flow-canonicalization-unranked-tensor.md`), which covers unranked tensors; checking `hasRank()` alone does not catch out-of-bounds indices on ranked tensors, so this can be filed alongside or combined with `F288`.
> The text was drafted with AI; read it and re-run the commands before filing. The headings are those of IREE's bug report form (component: Compiler).

# `ResolveShapedDim` asserts on a `tensor.dim` with an out-of-bounds constant index instead of leaving it unchanged

## What happened?

When the Flow dialect is loaded, `iree-flow-canonicalize` (or `canonicalize`) crashes with `Assertion 'idx < getRank() && "invalid index for shaped type"' failed` in `ResolveShapedDim` on a ranked `tensor.dim` whose constant index is out of bounds.

Caveats upfront—I am **not** saying this is a valid user program failing to compile:
- According to the `tensor.dim` documentation, an out-of-bounds dimension index has undefined behavior at runtime.
- I have not found a real program or pass that produces such a `tensor.dim`, and I only tested this on a single pass with assertions enabled (no end-to-end `iree-compile` reproducer).
- However, upstream MLIR's `tensor::DimOp::fold` explicitly treats out-of-bounds indices as still valid IR that canonicalization should not crash on ("Out of bound indices produce undefined behavior but are still valid IR. Don't choke on them."), and `mlir-opt --canonicalize` leaves the op unchanged and exits 0. I would expect IREE's `ResolveShapedDim` to leave the op unchanged as well rather than asserting.

## Steps to reproduce your issue

`upstream.mlir` (`@out_of_bound_dim_of_collapse_shape` from `mlir/test/Dialect/Tensor/canonicalize.mlir` in llvm-project, unmodified):

```mlir
func.func @out_of_bound_dim_of_collapse_shape(%t: tensor<?x?x?x7x?xf32>) -> index {
  %c5 = arith.constant 5 : index
  %0 = tensor.collapse_shape %t [[0], [1, 2, 3, 4]]
      : tensor<?x?x?x7x?xf32> into tensor<?x?xf32>
  %1 = tensor.dim %0, %c5 : tensor<?x?xf32>
  return %1 : index
}
```

```console
$ iree-opt upstream.mlir --pass-pipeline='builtin.module(func.func(iree-flow-canonicalize,iree-flow-initialize-empty-tensors))'
BuiltinTypeInterfaces.h.inc:658: bool mlir::ShapedType::isDynamicDim(unsigned int) const: Assertion `idx < getRank() && "invalid index for shaped type"' failed.
```

The stack trace shows `ResolveShapedDim::matchAndRewrite` at `FlowOpFolders.cpp:595`. `iree-flow-initialize-empty-tensors` is only present so that the Flow dialect (and its canonicalization patterns on `flow.tensor.reshape`) is loaded.

Controls:
- Upstream `mlir-opt --canonicalize` leaves `%dim = tensor.dim %collapsed, %c5 : tensor<?x?xf32>` unchanged and exits 0.
- A `tensor.dim` with an in-bounds constant index (`0` or `1` on a rank-2 tensor) exits 0 under the same `iree-opt` command.

## Version information

IREE `d7527a5cff72` (2026-12-11) with its llvm-project `d894eac40`, `iree-opt` with assertions, x86_64 Linux. `FlowOpFolders.cpp` has no commit on `main` since then (looked up on 2026-12-29); I did not build `main`.

## Additional context

In `ResolveShapedDim::matchAndRewrite` ([`compiler/src/iree/compiler/Dialect/Flow/IR/FlowOpFolders.cpp:583-600`](https://github.com/iree-org/iree/blob/d7527a5cff72/compiler/src/iree/compiler/Dialect/Flow/IR/FlowOpFolders.cpp#L583-L600)):

```cpp
struct ResolveShapedDim : OpRewritePattern<tensor::DimOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(tensor::DimOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getConstantIndex().has_value()) {
      return rewriter.notifyMatchFailure(
          op, "non-constant index dim ops are unsupported");
    }
    auto idx = op.getConstantIndex().value();

    // Fold static dims from the type.
    auto shapedType = cast<ShapedType>(op.getSource().getType());
    if (!shapedType.isDynamicDim(idx)) {
```

`ResolveShapedDim` is registered on `flow.tensor.reshape` ([line 630](https://github.com/iree-org/iree/blob/d7527a5cff72/compiler/src/iree/compiler/Dialect/Flow/IR/FlowOpFolders.cpp#L630)), so once the Flow dialect is loaded, every canonicalizer run applies it to all `tensor.dim` ops. Unlike upstream [`tensor::DimOp::fold`](https://github.com/llvm/llvm-project/blob/d894eac40963c3bb698bf28b0505fe305c50e24f/mlir/lib/Dialect/Tensor/IR/TensorOps.cpp#L955-L963), it does not check that `shapedType.hasRank()` or that `idx >= 0 && idx < shapedType.getRank()` before calling `shapedType.isDynamicDim(idx)`.

Checking `if (!shapedType.hasRank() || idx < 0 || idx >= shapedType.getRank()) return failure();` before calling `isDynamicDim(idx)` would match upstream `DimOp::fold` and avoid asserting on both unranked tensors and out-of-bounds indices. I did not build or test a fix.

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.
