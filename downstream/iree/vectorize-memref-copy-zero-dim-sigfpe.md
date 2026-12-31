> **Draft note (delete before filing).** For iree-org/iree, not llvm-project. F499. Not filed.
> Lower priority: zero-sized `memref.copy` dimensions are uncommon, and no end-to-end `iree-compile` reproducer reached this pass (though `one-shot-bufferize` emits such a copy from a hand-written `bufferization.materialize_in_destination`). Crashes with SIGFPE (integer division by zero, so it does not require assertions). Note: `F512` is an assertion on a different line of the same function (`getCopyTileSizes`, for `index`/`complex` element types).
> The text was drafted with AI; read it and re-run the commands before filing. The headings are those of IREE's bug report form (component: Compiler).

# `iree-codegen-vectorize-memref-copy` divides by zero (`SIGFPE`) on a `memref.copy` with a zero-sized dimension

## What happened?

`iree-codegen-vectorize-memref-copy` crashes with `SIGFPE` (integer division by zero, exit code 136) in `getCopyTileSizes` when given a `memref.copy` with a static dimension of size `0` (e.g., `memref<3x0x1xf32>` or `memref<0x4xf32>`).

A few caveats upfront:
- Zero-sized dimensions in `memref.copy` are uncommon.
- I do not have a full `iree-compile` reproducer that reaches this pass with a zero-sized copy; the reproducers below run `iree-codegen-vectorize-memref-copy` directly (or right after `one-shot-bufferize` on a hand-written `bufferization.materialize_in_destination`).

## Steps to reproduce your issue

`empty.mlir` (adapted from `@test_vectorize_copy` in `mlir/test/Dialect/Linalg/vectorization/linalg-ops-with-patterns.mlir` by changing the shape to `3x0x1`):

```mlir
func.func @test_vectorize_copy(%A : memref<3x0x1xf32>, %B : memref<3x0x1xf32>) {
  memref.copy %A, %B : memref<3x0x1xf32> to memref<3x0x1xf32>
  return
}
```

```console
$ iree-opt empty.mlir --pass-pipeline='builtin.module(func.func(iree-codegen-vectorize-memref-copy))'
#4 ... mlir::iree_compiler::getCopyTileSizes(mlir::linalg::CopyOp) compiler/src/iree/compiler/Codegen/Utils/Utils.cpp:2398:36
#7 ... TileLinalgCopy::matchAndRewrite(mlir::memref::CopyOp, mlir::PatternRewriter&) const compiler/src/iree/compiler/Codegen/Common/VectorizeMemrefCopy.cpp:39:31
... (exits 136 / SIGFPE)
```

`memref<0x4xf32>` hits the same `SIGFPE` at `Utils.cpp:2398`.

Upstream `one-shot-bufferize` produces such a copy from a hand-written `bufferization.materialize_in_destination`:

```mlir
func.func @materialize(%src: tensor<3x0x1xf32>, %dst: memref<3x0x1xf32>) {
  bufferization.materialize_in_destination %src in writable %dst : (tensor<3x0x1xf32>, memref<3x0x1xf32>) -> ()
  return
}
```

Running `iree-opt` with `--pass-pipeline='builtin.module(one-shot-bufferize)'` exits 0 and produces `memref.copy %0, %arg1 : memref<3x0x1xf32, strided<[?, ?, ?], offset: ?>> to memref<3x0x1xf32>`. Running `--pass-pipeline='builtin.module(one-shot-bufferize,func.func(iree-codegen-vectorize-memref-copy))'` crashes with `SIGFPE` at `Utils.cpp:2398`.

Controls:
- Replacing `0` with `1` (`memref<3x1x1xf32>`) exits 0 and vectorizes to `vector.transfer_read` / `vector.transfer_write`.
- `memref<0x64xf32>` exits 0 because the innermost dimension (`64`) exceeds `remPreferredCopyNumElementsDiv` (`4` for `f32`) and breaks out of the loop before reaching the `0` dimension.

## Version information

IREE `d7527a5cff72` (2026-12-11) with its llvm-project `d894eac40`, `iree-opt` with assertions, x86_64 Linux. `Utils.cpp` and `VectorizeMemrefCopy.cpp` have no commit on `main` since then (looked up on 2026-12-29); I did not build `main`.

## Additional context

In `getCopyTileSizes` ([`compiler/src/iree/compiler/Codegen/Utils/Utils.cpp:2375-2404`](https://github.com/iree-org/iree/blob/d7527a5cff72/compiler/src/iree/compiler/Codegen/Utils/Utils.cpp#L2375-L2404)), called from `TileLinalgCopy` ([`VectorizeMemrefCopy.cpp:39`](https://github.com/iree-org/iree/blob/d7527a5cff72/compiler/src/iree/compiler/Codegen/Common/VectorizeMemrefCopy.cpp#L39)):

```cpp
  for (auto [i, b] : llvm::enumerate(llvm::reverse(bounds))) {
    size_t index = bounds.size() - i - 1;
    // If the bound is dynamic or larger than what we can distribute, use
    // the remaining preferred elements and stop.
    if (ShapedType::isDynamic(b) || remPreferredCopyNumElementsDiv < b) {
      tileSizes[index] = remPreferredCopyNumElementsDiv;
      break;
    }
    tileSizes[index] = b;
    remPreferredCopyNumElementsDiv /= b;
    if (remPreferredCopyNumElementsDiv == 0) {
      break;
    }
  }
```

When `b == 0`, `ShapedType::isDynamic(b)` is false and `remPreferredCopyNumElementsDiv < 0` is false, so `remPreferredCopyNumElementsDiv /= b` divides by zero.

Erasing zero-element `memref.copy` ops in `TileLinalgCopy` (or returning `std::nullopt` in `getCopyTileSizes`—noting that `VectorizeMemrefCopyPass` also registers upstream `linalg::CopyVectorizationPattern`, which could still see the copy if it is only skipped rather than erased) would avoid the crash. I did not build or test a fix.

Related:
- #23121 fixed dynamic-dimension handling in `getCopyTileSizes`.

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.
