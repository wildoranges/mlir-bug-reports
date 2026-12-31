> **Draft note (delete before filing).** For iree-org/iree, not llvm-project. F512. Not filed.
> Lower priority: `iree-codegen-vectorize-memref-copy` runs in IREE's post-bufferization GPU tile-and-fuse pipeline (`LLVMGPU/Passes.cpp`), and no real program or end-to-end compilation was found that reaches it with an `index` or `complex` `memref.copy` (`index` cannot cross dispatch boundaries); only tested on an assertions build. Note: `F499` is a `SIGFPE` on a different line of the same function (`getCopyTileSizes`, for zero-sized dimensions).
> The text was drafted with AI; read it and re-run the commands before filing. The headings are those of IREE's bug report form (component: Compiler).

# `iree-codegen-vectorize-memref-copy` asserts on `memref.copy` with `index` or `complex` element types

## What happened?

`iree-codegen-vectorize-memref-copy` fails `Assertion 'isIntOrFloat() && "only integers and floats have a bitwidth"' failed` in `getCopyTileSizes` when given a `memref.copy` whose element type is `index` or `complex<f32>`.

A few caveats upfront:
- I have not found a real program or end-to-end `iree-compile` reproducer that brings an `index` or `complex` `memref.copy` to this pass (`index` values cannot cross dispatch boundaries, and this pass runs after bufferization in `addGPUTileAndFusePassPipeline`).
- The reproducers below run `iree-codegen-vectorize-memref-copy` directly via `iree-opt` (or after `one-shot-bufferize` on a hand-written `bufferization.materialize_in_destination`).
- This was only tested on a build with assertions enabled.

`memref.copy` accepts arbitrary element types, and `TileLinalgCopy` already handles `getCopyTileSizes` returning `std::nullopt` by leaving the copy un-tiled.

## Steps to reproduce your issue

`index.mlir` (adapted from `@test_vectorize_copy` in `mlir/test/Dialect/Linalg/vectorization/linalg-ops-with-patterns.mlir` by changing the shape and element type to `memref<4xindex>`):

```mlir
func.func @test_vectorize_copy(%A : memref<4xindex>, %B : memref<4xindex>) {
  memref.copy %A, %B : memref<4xindex> to memref<4xindex>
  return
}
```

```console
$ iree-opt index.mlir --pass-pipeline='builtin.module(func.func(iree-codegen-vectorize-memref-copy))'
Types.cpp:125: unsigned int mlir::Type::getIntOrFloatBitWidth() const: Assertion `isIntOrFloat() && "only integers and floats have a bitwidth"' failed.
```

The stack trace shows `getCopyTileSizes(mlir::linalg::CopyOp)` at `Utils.cpp:2382`, called from `TileLinalgCopy::matchAndRewrite` at `VectorizeMemrefCopy.cpp:39`.

`memref<4xcomplex<f32>>` triggers the same assertion at the same location.

Upstream `one-shot-bufferize` produces such a copy from a hand-written `bufferization.materialize_in_destination`:

```mlir
func.func @materialize(%src: tensor<4xindex>, %dst: memref<4xindex>) {
  bufferization.materialize_in_destination %src in writable %dst : (tensor<4xindex>, memref<4xindex>) -> ()
  return
}
```

Running `--pass-pipeline='builtin.module(one-shot-bufferize)'` exits 0 and produces `memref.copy %0, %arg1 : memref<4xindex, strided<[?], offset: ?>> to memref<4xindex>`. Running `--pass-pipeline='builtin.module(one-shot-bufferize,func.func(iree-codegen-vectorize-memref-copy))'` fails with the same assertion.

Control: changing `index` to `i64` (`memref<4xi64>`) exits 0 and lowers the copy cleanly.

## Version information

IREE `d7527a5cff72` (2026-12-11) with its llvm-project `d894eac40`, `iree-opt` with assertions, x86_64 Linux. `Utils.cpp` and `VectorizeMemrefCopy.cpp` have no commit on `main` since then (looked up on 2026-12-29); I did not build `main`.

## Additional context

In `getCopyTileSizes` ([`compiler/src/iree/compiler/Codegen/Utils/Utils.cpp:2375-2383`](https://github.com/iree-org/iree/blob/d7527a5cff72/compiler/src/iree/compiler/Codegen/Utils/Utils.cpp#L2375-L2383)), called from `TileLinalgCopy` ([`VectorizeMemrefCopy.cpp:39-44`](https://github.com/iree-org/iree/blob/d7527a5cff72/compiler/src/iree/compiler/Codegen/Common/VectorizeMemrefCopy.cpp#L39-L44)):

```cpp
std::optional<SmallVector<int64_t>> getCopyTileSizes(linalg::CopyOp copyOp) {
  auto type =
      dyn_cast<MemRefType>(copyOp.getDpsInputOperand(0)->get().getType());
  if (!type) {
    return std::nullopt;
  }
  SmallVector<int64_t> bounds = copyOp.getStaticLoopRanges();
  int64_t elementBitWidth = type.getElementTypeBitWidth();
```

`getElementTypeBitWidth()` calls `Type::getIntOrFloatBitWidth()`, which asserts `isIntOrFloat()`. Returning `std::nullopt` when `!type.getElementType().isIntOrFloat()` (or querying `DataLayout` for `index` if tiling `index` copies is desired) lets `TileLinalgCopy` bail out cleanly. I did not build or test a fix.

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.
