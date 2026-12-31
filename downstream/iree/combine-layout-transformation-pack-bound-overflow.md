> **Draft note (delete before filing).** For iree-org/iree, not llvm-project. F623. Not filed.
> High priority: `iree-compile` with default flags crashes with an assertion failure on two unmodified IREE e2e tests (`tests/e2e/linalg/pack.mlir` and `pack_dynamic_inner_tiles.mlir`) for both CUDA and ROCm, triggered by `util.assume.int` upper bounds emitted by IREE's own `iree-stream-annotate-dispatch-assumptions` pass. Against it: both tests are excluded from GPU CI due to an unrelated accuracy issue (#20294), the crash is an assertion (release behavior not tested), the MLIR helper `getConstantBound64` documents that it asserts on overflow (so whether IREE or MLIR should change is debatable), and disabling `--iree-llvmgpu-test-combine-layout-transformation` (enabled by default) compiles cleanly. Read PR #23035, PR #25367, and issue #24483 first.
> The text was drafted with AI; read it and re-run the commands before filing. The headings are those of IREE's bug report form (component: Compiler).

# Compiling dynamic `linalg.pack` to CUDA or ROCm asserts in `CombineLayoutTransformation` (`Too many bits for int64_t`)

## What happened?

`iree-compile` crashes with an assertion failure in `llvm::APInt::getSExtValue()` (`Too many bits for int64_t`) when compiling IREE's own dynamic `linalg.pack` e2e tests (`tests/e2e/linalg/pack.mlir` and `tests/e2e/linalg/pack_dynamic_inner_tiles.mlir`) for CUDA or ROCm with default flags.

A few caveats upfront:
- Both test files are excluded from GPU test targets in `tests/e2e/linalg/BUILD.bazel` (citing #20294, which is a separate accuracy issue on a static test case on gfx942; the value-bounds query that crashes here was added later in #23035).
- This was only tested on a build with assertions enabled; I did not test a build without assertions.
- The pass option `--iree-llvmgpu-test-combine-layout-transformation` has `test` in its name, though it is enabled by default in the normal GPU compilation pipeline. Disabling it makes both files compile cleanly for CUDA and ROCm (I did not run the compiled modules on a GPU).
- Upstream MLIR's `IntegerRelation::getConstantBound64` documents that it is unsafe and asserts if a bound does not fit in `int64_t`, so there is a design question of whether `ValueBoundsConstraintSet::computeConstantBound` in MLIR or IREE's caller (or `UtilExternalModels.cpp`'s signedness conversion) should guard against this.
- The unsigned upper bound written by `iree-stream-annotate-dispatch-assumptions` is itself valid as an unsigned integer; the overflow happens when value-bounds analysis converts and combines it in signed 64-bit arithmetic. I did not run a control with that annotation pass removed.

## Steps to reproduce your issue

`dynamic_pack_simple.mlir` (the function `@dynamic_pack_simple` from `tests/e2e/linalg/pack.mlir` in IREE, unmodified):

```mlir
func.func @dynamic_pack_simple() {
  %iree_input = flow.tensor.dynamic_constant dense<[
    [0, 1, 2, 3],
    [4, 5, 6, 7],
    [8, 9, 10, 11],
    [12, 13, 14, 15]]> : tensor<4x4xi32> -> tensor<?x?xi32>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %in_d0 = tensor.dim %iree_input, %c0 : tensor<?x?xi32>
  %in_d1 = tensor.dim %iree_input, %c1 : tensor<?x?xi32>
  %out_d0 = arith.ceildivui %in_d0, %c2 : index
  %out_d1 = arith.ceildivui %in_d1, %c2 : index
  %init = tensor.empty(%out_d0, %out_d1) : tensor<?x?x2x2xi32>
  %pack = linalg.pack %iree_input inner_dims_pos = [0, 1] inner_tiles = [2, 2] into %init
      : tensor<?x?xi32> -> tensor<?x?x2x2xi32>
  %cast = tensor.cast %pack : tensor<?x?x2x2xi32> to tensor<2x2x2x2xi32>
  check.expect_eq_const(%cast, dense<[[[[0, 1], [4, 5]], [[2, 3], [6, 7]]], [[[8, 9], [12, 13]], [[10 ,11], [14, 15]]]]> : tensor<2x2x2x2xi32>) : tensor<2x2x2x2xi32>
  return
}
```

```console
$ iree-compile dynamic_pack_simple.mlir --iree-hal-target-backends=cuda --mlir-disable-threading -o /dev/null
APInt.h:1585: int64_t llvm::APInt::getSExtValue() const: Assertion `getSignificantBits() <= 64 && "Too many bits for int64_t"' failed.
```

The crash stack goes through:
- `mlir::ValueBoundsConstraintSet::computeConstantBound(...)` (`ValueBoundsOpInterface.cpp:704`)
- `mlir::iree_compiler::foldPadIntoMapStore(...)` (`CombineLayoutTransformation.cpp:398`)
- `mlir::iree_compiler::foldPackIntoMapStore(...)` (`CombineLayoutTransformation.cpp:549`)
- `GPUCombineLayoutTransformationPass::runOnOperation()`

The same assertion triggers with `--iree-hal-target-backends=rocm --iree-rocm-target=gfx942`, and on the full unmodified files `tests/e2e/linalg/pack.mlir` and `tests/e2e/linalg/pack_dynamic_inner_tiles.mlir` for both `cuda` and `rocm` (`gfx942`). (In `pack_dynamic_inner_tiles.mlir`, the failing case is also a dynamic outer dimension with static inner tiles, not the dynamic inner tile case.)

Controls:
- Adding `--iree-llvmgpu-test-combine-layout-transformation=false` exits 0 for both `cuda` and `rocm`.
- Compiling with `--iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=generic` exits 0.

## Version information

IREE `d7527a5cff72` (2026-12-11) with its llvm-project `d894eac40`, `iree-compile` with assertions, x86_64 Linux. Checked `main` commits on 2026-12-29: `CombineLayoutTransformation.cpp` has only one commit since then (#25367, `7c4a42da03a7`), `UtilExternalModels.cpp` has none, and upstream `ValueBoundsOpInterface.cpp` has none; I did not build `main`.

## Additional context

In `foldPadIntoMapStore` ([`compiler/src/iree/compiler/Codegen/Common/CombineLayoutTransformation.cpp:398-402`](https://github.com/iree-org/iree/blob/d7527a5cff72/compiler/src/iree/compiler/Codegen/Common/CombineLayoutTransformation.cpp#L398-L402)):

```cpp
    auto ubConstantBound = ValueBoundsConstraintSet::computeConstantBound(
        presburger::BoundType::UB,
        ValueBoundsConstraintSet::Variable(diffMap, ValueRange{ub, lb}),
        /*stopCondition=*/stopConditionFn);
    return succeeded(ubConstantBound) && *ubConstantBound <= 0;
```

How the overflowing bound arises:
1. `iree-stream-annotate-dispatch-assumptions` attaches `util.assume.int` upper bounds to the dispatch's outer dynamic dimensions computed by `arith.ceildivui %in_dim, %tile`:
   - In `@dynamic_pack_simple` (tile size 2), `umax` is `9223372036854775808` ($2^{63}$). In [`UtilExternalModels.cpp:507`](https://github.com/iree-org/iree/blob/d7527a5cff72/compiler/src/iree/compiler/ExternalInterfaces/UtilExternalModels.cpp#L506-L508), this `uint64_t` `max` is passed to `cstr.bound(result) <= *max` (taking `int64_t`), wrapping to $-2^{63}$; multiplying by the tile size produces $-2^{64}$, which does not fit in signed 64 bits.
   - In `pack_dynamic_inner_tiles.mlir` (tile sizes 16 and 32), `umax` is $2^{59}$ / $2^{60}$, and multiplying by the tile size produces $2^{64}$, which also does not fit in signed 64 bits.
2. `computeConstantBound` calls `cstr.cstr.getConstantBound64(type, pos)` ([`ValueBoundsOpInterface.cpp:704`](https://github.com/llvm/llvm-project/blob/d894eac40963c3bb698bf28b0505fe305c50e24f/mlir/lib/Interfaces/ValueBoundsOpInterface.cpp#L704)), which delegates to [`IntegerRelation::getConstantBound64`](https://github.com/llvm/llvm-project/blob/d894eac40963c3bb698bf28b0505fe305c50e24f/mlir/include/mlir/Analysis/Presburger/IntegerRelation.h#L633-L638) ("This is unsafe and will assert-fail if the value does not fit in an `int64_t`").

Related:
- #23035 added the `computeConstantBound` call in `foldPadIntoMapStore`.
- #25367 (merged 2026-12-14) changed the same call site to pass `options.closedUB = true` so an exact 0 bound is not incremented to 1. By reading the patch, `getConstantBound64` still runs before the `ubAdjustment` is applied, so #25367 does not prevent the `APInt::getSExtValue()` assertion (I did not build with #25367 applied).
- #24483 (open) reports another consumer (`hoistOneStaticallyBoundAllocation`) getting a huge upper bound from `computeConstantBound` via `util.assume.int` `umax` annotations.

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.
