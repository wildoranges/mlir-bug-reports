> **Draft note (delete before filing).** For iree-org/iree, not llvm-project. F603. Not filed.
> Lower priority: pass-alone only, no producer pass or full compile found, `canonicalize` folds 0-D `vector.reduction` away beforehand, and the `vector.reduction` op description ("restricted to 1-D vectors") conflicts with its verifier (which explicitly accepts 0-D and 1-D vectors). Filed separately from the scalar `vector.contract` assertion in `SPIRVInitialVectorLowering.cpp` because the legality caveats and functions differ; could be cross-linked or combined with it if preferred.
> The text was drafted with AI; read it and re-run the commands before filing. The headings are those of IREE's bug report form (component: Compiler).

# `iree-spirv-initial-vector-lowering` asserts on 0-D `vector.reduction`

## What happened?

`iree-spirv-initial-vector-lowering` fails `Assertion 'srcVectorType.getRank() == 1' failed` in `getNativeVectorShapeImpl(vector::ReductionOp)` when given a 0-D `vector.reduction` (`vector<f32> into f32`).

A few caveats upfront:
- I only reproduced this by running `iree-spirv-initial-vector-lowering` directly via `iree-opt`. I have not found a full `iree-compile` reproducer or an upstream/IREE pass that produces a 0-D `vector.reduction` reaching this pass.
- Running `--canonicalize` beforehand folds the 0-D `vector.reduction` into `vector.extract %arg0[]` and avoids the crash.
- There is a conflict in upstream MLIR's `vector.reduction` definition: its description says it is "restricted to 1-D vectors", while its verifier explicitly says "Verify for 0-D and 1-D vector" and accepts rank 0, and upstream tests include 0-D `vector.reduction`.
- This was only tested with assertions enabled; without assertions, the next line calls `srcVectorType.getDimSize(0)` on an empty shape.

IREE previously handled 0-D vectors for elementwise ops in this same pass (#22730), which is why I am reporting the missing case in the `vector.reduction` branch.

## Steps to reproduce your issue

`interface.mlir` (`@reduce_0d_f32` from `mlir/test/Conversion/VectorToLLVM/vector-to-llvm-interface.mlir` in llvm-project, unmodified):

```mlir
func.func @reduce_0d_f32(%arg0: vector<f32>) -> f32 {
  %0 = vector.reduction <add>, %arg0 : vector<f32> into f32
  return %0 : f32
}
```

```console
$ iree-opt interface.mlir --pass-pipeline='builtin.module(func.func(iree-spirv-initial-vector-lowering))'
iree-opt: iree/compiler/src/iree/compiler/Codegen/SPIRV/SPIRVInitialVectorLowering.cpp:228: SmallVector<int64_t> mlir::iree_compiler::(anonymous namespace)::getNativeVectorShapeImpl(vector::ReductionOp): Assertion `srcVectorType.getRank() == 1' failed.
```

Running `canonicalize` first succeeds and folds the reduction:

```console
$ iree-opt interface.mlir --pass-pipeline='builtin.module(func.func(canonicalize,iree-spirv-initial-vector-lowering))'
module {
  func.func @reduce_0d_f32(%arg0: vector<f32>) -> f32 {
    %0 = vector.extract %arg0[] : f32 from vector<f32>
    return %0 : f32
  }
}
```

A 1-D `vector.reduction` (`vector<16xf16> into f16`) succeeds through `iree-spirv-initial-vector-lowering`.

## Version information

IREE `d7527a5cff72` (2026-12-11) with its llvm-project `d894eac40`, `iree-opt` with assertions, x86_64 Linux. `SPIRVInitialVectorLowering.cpp` has no commit on `main` since then (looked up on 2026-12-29); I did not build `main`.

## Additional context

In [`compiler/src/iree/compiler/Codegen/SPIRV/SPIRVInitialVectorLowering.cpp`](https://github.com/iree-org/iree/blob/d7527a5cff72/compiler/src/iree/compiler/Codegen/SPIRV/SPIRVInitialVectorLowering.cpp#L226-L231):

```cpp
SmallVector<int64_t> getNativeVectorShapeImpl(vector::ReductionOp op) {
  VectorType srcVectorType = op.getSourceVectorType();
  assert(srcVectorType.getRank() == 1); // Guaranteed by semantics
  int64_t vectorSize = getComputeVectorSize(srcVectorType.getDimSize(0));
  return {vectorSize};
}
```

In the same file, `getNativeVectorShape` already checks `if (vecType.getRank() == 0)` for elementwise ops ([lines 258–260](https://github.com/iree-org/iree/blob/d7527a5cff72/compiler/src/iree/compiler/Codegen/SPIRV/SPIRVInitialVectorLowering.cpp#L258-L260)), added in #22730 ("Handle 0d vectors during unrolling"), but `getNativeVectorShapeImpl(vector::ReductionOp)` assumes rank 1. Returning `std::nullopt` (or handling `rank == 0`) when `srcVectorType.getRank() == 0` would avoid the assertion and the out-of-bounds `getDimSize(0)`. I did not build or test a fix.

Related:
- #22730 fixed 0-D vector unrolling for elementwise operations in `SPIRVInitialVectorLowering.cpp` and added `initial_vector_lowering_0d.mlir`, but did not update `vector::ReductionOp`.
- #20579 is an open crash in the same pass, but in `getMemoryVectorSize` on `index` types.

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.
