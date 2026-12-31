> **Draft note (delete before filing).** For iree-org/iree, not llvm-project. F602. Not filed.
> Mid priority: `iree-spirv-initial-vector-lowering` asserts on a legal scalar-result `vector.contract` produced by `iree-codegen-generic-vectorization`, and those two passes run adjacent in `BaseVectorize`. Against it: no full compilation or retained real compile reaches it (default configuration routes reductions without parallel dims to `BaseDistribute` or `SubgroupReduce`), only tested on an assertions build, and the primary `linalg.dot` reproducer operates on memrefs while the SPIR-V pipeline vectorizes tensors after generalizing named ops (a tensor `linalg.dot` reproducer hits the same assertion). Note: another assertion in the same file (`SPIRVInitialVectorLowering.cpp`, on 0-D `vector.reduction`) is drafted separately and could be cross-linked or combined if preferred.
> The text was drafted with AI; read it and re-run the commands before filing. The headings are those of IREE's bug report form (component: Compiler).

# `iree-spirv-initial-vector-lowering` asserts on `vector.contract` with a scalar or 0-D vector result

## What happened?

`iree-spirv-initial-vector-lowering` fails an `ArrayRef` bounds assertion in `getInnermostParallelDim` when unrolling a `vector.contract` whose result is a scalar (e.g., from vectorizing a `linalg.dot`) or a 0-D vector (`vector<f32>`).

A few caveats upfront:
- I do not have an end-to-end `iree-compile` reproducer. Under default configuration, reductions without parallel dimensions are routed to other SPIR-V pipelines (such as `BaseDistribute`, which does not run this pass, or `SubgroupReduce`, which lowers to `vector.reduction` with contraction disabled).
- The reproducer below runs `iree-codegen-generic-vectorization` (default options) directly followed by `iree-spirv-initial-vector-lowering`—the two passes sit adjacent in `addSPIRVBaseVectorizePassPipeline`, though the full pipeline also runs tiling, generalization, and bufferization around them.
- This was only tested on a build with assertions enabled; without assertions, `resultMap.getNumResults() - 1` underflows to `UINT_MAX` and indexes out of bounds.

The `vector.contract` operation documentation explicitly supports contractions with no parallel dimensions (scalar or 0-D vector accumulator/result, such as a dot product).

## Steps to reproduce your issue

`dot.mlir` (the function `@contraction_dot` from `mlir/test/Dialect/Linalg/vectorization/linalg-ops-with-patterns.mlir` in llvm-project, unmodified):

```mlir
func.func @contraction_dot(%A: memref<1584xf32>, %B: memref<1584xf32>, %C: memref<f32>) {
  linalg.dot ins(%A, %B: memref<1584xf32>, memref<1584xf32>)
            outs(%C: memref<f32>)
  return
}
```

```console
$ iree-opt dot.mlir --pass-pipeline='builtin.module(func.func(iree-codegen-generic-vectorization,iree-spirv-initial-vector-lowering))'
ArrayRef.h:247: const T &llvm::ArrayRef<mlir::AffineExpr>::operator[](size_t) const [T = mlir::AffineExpr]: Assertion `Index < Length && "Invalid index!"' failed.
```

The stack trace shows `getInnermostParallelDim(mlir::vector::ContractionOp)` at `SPIRVInitialVectorLowering.cpp:195`, called from `getNativeVectorShapeImpl(mlir::vector::ContractionOp, bool)` at `:206`.

Running `iree-codegen-generic-vectorization` alone succeeds and produces:

```mlir
#map = affine_map<(d0) -> (d0)>
#map1 = affine_map<(d0) -> ()>
...
%5 = vector.contract {indexing_maps = [#map, #map, #map1], iterator_types = ["reduction"], kind = #vector.kind<add>} %1, %2, %4 : vector<1584xf32>, vector<1584xf32> into f32
```

A tensor `linalg.dot` (`@bufferize_dot` from `mlir/test/Dialect/Linalg/bufferize.mlir`, on `tensor<4xf32>`) hits the same assertion with the same pipeline.

Running `iree-spirv-initial-vector-lowering` alone on a scalar-result `vector.contract` (`contract.mlir`, `@negative_contract_broadcast_one_sided_unit_dim_reduction` from `mlir/test/Dialect/Vector/vector-reduce-to-contract.mlir`) hits the same assertion:

```mlir
#map0 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#map1 = affine_map<(d0, d1, d2) -> ()>

func.func @negative_contract_broadcast_one_sided_unit_dim_reduction(%arg0 : vector<2xbf16>, %arg1 : bf16) -> bf16 {
  %zero = arith.constant 0.0 : bf16
  %lhs = vector.shape_cast %arg0 : vector<2xbf16> to vector<1x1x2xbf16>
  %rhs = vector.broadcast %arg1 : bf16 to vector<1x1x2xbf16>
  %result = vector.contract {
    indexing_maps = [#map0, #map0, #map1],
    iterator_types = ["reduction", "reduction", "reduction"],
    kind = #vector.kind<add>
  } %lhs, %rhs, %zero : vector<1x1x2xbf16>, vector<1x1x2xbf16> into bf16
  return %result : bf16
}
```

```console
$ iree-opt contract.mlir --pass-pipeline='builtin.module(func.func(iree-spirv-initial-vector-lowering))'
ArrayRef.h:247: const T &llvm::ArrayRef<mlir::AffineExpr>::operator[](size_t) const [T = mlir::AffineExpr]: Assertion `Index < Length && "Invalid index!"' failed.
```

For comparison, a `linalg.matmul` (which has parallel dimensions) succeeds through the two-pass pipeline, and a `vector.contract` with a non-0-D vector result succeeds through `iree-spirv-initial-vector-lowering`.

## Version information

IREE `d7527a5cff72` (2026-12-11) with its llvm-project `d894eac40`, `iree-opt` with assertions, x86_64 Linux. `SPIRVInitialVectorLowering.cpp` has no commit on `main` since then (looked up on 2026-12-29); I did not build `main`.

## Additional context

In [`compiler/src/iree/compiler/Codegen/SPIRV/SPIRVInitialVectorLowering.cpp`](https://github.com/iree-org/iree/blob/d7527a5cff72/compiler/src/iree/compiler/Codegen/SPIRV/SPIRVInitialVectorLowering.cpp#L193-L214):

```cpp
unsigned getInnermostParallelDim(vector::ContractionOp contract) {
  AffineMap resultMap = contract.getIndexingMapsArray().back();
  return resultMap.getDimPosition(resultMap.getNumResults() - 1);
}

SmallVector<int64_t> getNativeVectorShapeImpl(vector::ContractionOp op,
                                              bool targetSupportsDotProd) {
  bool lowerToInnerProd =
      targetSupportsDotProd && succeeded(detectI8ToI32Matmul(op));
  unsigned unrollDim =
      lowerToInnerProd ? getReductionDim(op) : getInnermostParallelDim(op);
```

When `vector.contract` has a scalar or 0-D vector result, `resultMap` is `(d0, ...) -> ()`, so `resultMap.getNumResults()` is `0` and `resultMap.getNumResults() - 1` underflows before indexing into `resultMap.getResults()`.

In [`compiler/src/iree/compiler/Codegen/SPIRV/Passes.cpp`](https://github.com/iree-org/iree/blob/d7527a5cff72/compiler/src/iree/compiler/Codegen/SPIRV/Passes.cpp#L335-L339), `addSPIRVBaseVectorizePassPipeline` runs `createGenericVectorizationPass` with default options immediately before `addSPIRVVectorLoweringPasses` (which starts with [`createSPIRVInitialVectorLoweringPass`](https://github.com/iree-org/iree/blob/d7527a5cff72/compiler/src/iree/compiler/Codegen/SPIRV/Passes.cpp#L131-L132)).

When there are no parallel dimensions (`resultMap.getNumResults() == 0`), `getNativeVectorShapeImpl` could fall back to unrolling along a reduction dimension (e.g., via `getReductionDim(op)`) or return `std::nullopt` to skip unrolling the contraction. I did not build or test a fix.

Related:
- #20579 is an open crash in the same pass, but in `getMemoryVectorSize` on `index` element types (unrelated to `getInnermostParallelDim`).

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.
