> **Draft note (delete before filing).** For iree-org/iree, not llvm-project. F628. Not filed.
> Mid priority: `iree-dispatch-creation-fold-unit-extent-dims` (and full `iree-compile`) asserts on two unmodified functions from IREE's own `DispatchCreation/test/form_dispatch_regions.mlir`. Against it: the input is hand-written `iree_linalg_ext.scatter` from a unit test whose RUN line does not run this pass; StableHLO, Torch, and TOSA frontends always emit rank-2 `indices` (so no real frontend producer was found); only tested on an assertions build. Read PR #19704 and PR #21379 first.
> The text was drafted with AI; read it and re-run the commands before filing. The headings are those of IREE's bug report form (component: Compiler).

# `DropScatterUnitIndexDepth` asserts on `iree_linalg_ext.scatter` with no batch dimensions (`indices` of shape `tensor<1xi64>`)

## What happened?

`iree-dispatch-creation-fold-unit-extent-dims` (and full `iree-compile`, which runs this pass unconditionally during global optimization) crashes with `Assertion 'Begin <= End && "Begin must be less or equal to End."' failed` when given a legal `iree_linalg_ext.scatter` with 0 batch dimensions and a unit index depth (`indices` of shape `tensor<1xi64>`).

A few caveats upfront:
- The reproducer is an unmodified test function from IREE's `compiler/src/iree/compiler/DispatchCreation/test/form_dispatch_regions.mlir` (`@place_truncf_in_consumer_dispatch`; `@place_truncf_in_producer_dispatch` in the same file hits the same crash). That test's `RUN` line only runs `iree-dispatch-creation-form-dispatch-regions`, not `iree-dispatch-creation-fold-unit-extent-dims`.
- I did not find a real frontend program that produces rank-1 `indices` with `batchRank == 0` (by reading source, the StableHLO, Torch, and TOSA lowerings emit 2-D `indices`). Adding a leading unit batch dimension (`tensor<1x1xi64>`) avoids the crash.
- This was only tested on a build with assertions enabled. By reading the source, without assertions `llvm::seq<int64_t>(0, -1)` would iterate from `0` downward/wrapping until memory is exhausted (I did not run a non-assertions build).

## Steps to reproduce your issue

`consumer.mlir` (`@place_truncf_in_consumer_dispatch` from `compiler/src/iree/compiler/DispatchCreation/test/form_dispatch_regions.mlir`, unmodified):

```mlir
util.func public @place_truncf_in_consumer_dispatch(%arg0: tensor<75600xf32>, %arg1: tensor<1xi64>, %arg2: tensor<100x75600xbf16>) -> tensor<100x75600xbf16> {
  %cst = arith.constant 0.000000e+00 : f32
  %3 = tensor.empty() : tensor<75600xbf16>
  %4 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%arg0 : tensor<75600xf32>) outs(%3 : tensor<75600xbf16>) {
  ^bb0(%in: f32, %out: bf16):
    %6 = arith.truncf %in : f32 to bf16
    linalg.yield %6 : bf16
  } -> tensor<75600xbf16>
  %5 = iree_linalg_ext.scatter dimension_map = [0] unique_indices(true) ins(%4, %arg1 : tensor<75600xbf16>, tensor<1xi64>) outs(%arg2 : tensor<100x75600xbf16>) {
  ^bb0(%arg3: bf16, %arg4: bf16):
    iree_linalg_ext.yield %arg3 : bf16
  } -> tensor<100x75600xbf16>
  util.return %5 : tensor<100x75600xbf16>
}
```

Single pass via `iree-opt`:

```console
$ iree-opt consumer.mlir --pass-pipeline='builtin.module(iree-dispatch-creation-fold-unit-extent-dims)'
iree-opt: iree/third_party/llvm-project/llvm/include/llvm/ADT/Sequence.h:309: llvm::iota_range<long>::iota_range(T, T, bool) [T = long]: Assertion `Begin <= End && "Begin must be less or equal to End."' failed.
```

Full compilation via `iree-compile`:

```console
$ iree-compile consumer.mlir --iree-hal-target-device=local --iree-hal-local-target-device-backends=llvm-cpu --iree-llvmcpu-target-cpu=generic -o /dev/null
iree-compile: iree/third_party/llvm-project/llvm/include/llvm/ADT/Sequence.h:309: llvm::iota_range<long>::iota_range(T, T, bool) [T = long]: Assertion `Begin <= End && "Begin must be less or equal to End."' failed.
```

The stack trace is in `DropScatterUnitIndexDepth::matchAndRewrite` (`ReshapeFusion.cpp`).

Control: adding a leading batch dimension of size 1 (`%arg1: tensor<1x1xi64>` and `%arg0: tensor<1x75600xf32>`) exits 0 under `iree-dispatch-creation-fold-unit-extent-dims`.

## Version information

IREE `d7527a5cff72` (2026-12-11) with its llvm-project `d894eac40`, `iree-opt` and `iree-compile` with assertions, x86_64 Linux. `ReshapeFusion.cpp` has no commit on `main` since then (looked up on 2026-12-29); I did not build `main`.

## Additional context

In `DropScatterUnitIndexDepth::matchAndRewrite` ([`compiler/src/iree/compiler/Dialect/LinalgExt/Transforms/ReshapeFusion.cpp:640-653`](https://github.com/iree-org/iree/blob/d7527a5cff72/compiler/src/iree/compiler/Dialect/LinalgExt/Transforms/ReshapeFusion.cpp#L640-L653)):

```cpp
    llvm::ArrayRef<int64_t> indicesShape =
        scatterOp.getIndicesType().getShape();
    int64_t batchRank = scatterOp.getBatchRank();
    if (indicesShape.size() == batchRank || indicesShape.back() != 1) {
      return failure();
    }
    SmallVector<ReassociationIndices> reassoc;
    reassoc.reserve(indicesShape.size());
    for (auto i : llvm::seq<int64_t>(0, batchRank - 1)) {
      reassoc.emplace_back(1, i);
    }
    reassoc.push_back(ReassociationIndices{batchRank - 1, batchRank});
```

When `indices` is `tensor<1xi64>` with `batchRank == 0`:
1. `indicesShape.size()` is `1 != 0`, and `indicesShape.back() == 1`, so the guard at line 644 passes.
2. Line 649 constructs `llvm::seq<int64_t>(0, -1)`, hitting the `Begin <= End` assertion (and line 652 would also push `{-1, 0}` as reassociation indices, because there is no preceding batch dimension to collapse the index depth into—nor can `indices` be collapsed to 0-D, which `ScatterOp`'s verifier rejects).

Guarding `batchRank == 0` in the early return (`if (batchRank == 0 || indicesShape.size() == batchRank || indicesShape.back() != 1)`) would leave the op untouched. I did not build or test a fix.

Related:
- #19704 added `DropScatterUnitIndexDepth`.
- #21379 added `@place_truncf_in_consumer_dispatch` and `@place_truncf_in_producer_dispatch` to `form_dispatch_regions.mlir`.

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.
