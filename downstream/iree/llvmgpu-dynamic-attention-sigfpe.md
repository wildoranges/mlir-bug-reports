> **Draft note (delete before filing).** For iree-org/iree, not llvm-project. F624. Not filed.
> Mid priority: `iree-compile` crashes with SIGFPE (integer division by zero, so it hits even without assertions) on an unmodified IREE e2e test for CUDA and ROCm. Strictly framed as "should emit a clean diagnostic instead of SIGFPE", not "valid input fails to compile", because PRs #23304 and #23544 note that GPU backends (e.g. AMDGPU) do not support dynamic attention and exclude this test from GPU targets. Read issue #23277 first.
> The text was drafted with AI; read it and re-run the commands before filing. The headings are those of IREE's bug report form (component: Compiler).

# Compiling dynamic attention to CUDA or ROCm crashes with SIGFPE in `setAttentionReductionConfig` instead of emitting a diagnostic

## What happened?

`iree-compile` crashes with `SIGFPE` (integer division by zero, exit code 136) in `setAttentionReductionConfig` when compiling an `iree_linalg_ext.attention` op whose innermost K1 dimension is dynamic for CUDA or ROCm.

I am reporting the compiler crash, not expecting this input to succeed on GPU backends:
- PRs #23304 and #23544 explicitly state that backends such as AMDGPU do not support dynamic attention and exclude `tests/e2e/linalg_ext_ops/dynamic_attention.mlir` from the `cuda`, `rocm`, `metal`, and `vulkan` test targets in `tests/e2e/linalg_ext_ops/BUILD.bazel`.
- The preceding intrinsic-based path (`setAttentionIntrinsicBasedVectorDistributionConfig`) already rejects dynamic innermost dims cleanly ("just not tested enough to enable it"), and disabling vector distribution (`--iree-codegen-llvmgpu-use-vector-distribution=false`) emits a compilation error (exit code 1) instead of crashing.
- I would expect `setAttentionReductionConfig` to return failure / emit a diagnostic rather than dividing by zero.

## Steps to reproduce your issue

`dynamic_attention_3x4.mlir` (the function `@dynamic_attention_3x4` from `tests/e2e/linalg_ext_ops/dynamic_attention.mlir` in IREE, unmodified):

```mlir
func.func @dynamic_attention_3x4() {
  // batch=1, seq_len=3, head_dim=4
  %query = flow.tensor.dynamic_constant dense<[[[0.1, 0.2, 0.3, 0.4],
                                                [0.5, 0.6, 0.7, 0.8],
                                                [0.9, 1.0, 1.1, 1.2]]]>
    : tensor<1x3x4xf32> -> tensor<?x?x?xf32>
  %key = flow.tensor.dynamic_constant dense<[[[0.1, 0.2, 0.3, 0.4],
                                              [0.5, 0.6, 0.7, 0.8],
                                              [0.9, 1.0, 1.1, 1.2]]]>
    : tensor<1x3x4xf32> -> tensor<?x?x?xf32>
  %value = flow.tensor.dynamic_constant dense<[[[0.1, 0.2, 0.3, 0.4],
                                                [0.5, 0.6, 0.7, 0.8],
                                                [0.9, 1.0, 1.1, 1.2]]]>
    : tensor<1x3x4xf32> -> tensor<?x?x?xf32>

  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %batch = tensor.dim %query, %c0 : tensor<?x?x?xf32>
  %seq_len = tensor.dim %query, %c1 : tensor<?x?x?xf32>
  %head_dim = tensor.dim %query, %c2 : tensor<?x?x?xf32>

  %init = tensor.empty(%batch, %seq_len, %head_dim) : tensor<?x?x?xf32>
  %scale = arith.constant 0.5 : f32

  %result = iree_linalg_ext.attention <
    indexing_maps = [
      affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2)>,
      affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d2)>,
      affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d4)>,
      affine_map<(d0, d1, d2, d3, d4) -> ()>,
      affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d4)>
    ]
  > ins(%query, %key, %value, %scale : tensor<?x?x?xf32>, tensor<?x?x?xf32>, tensor<?x?x?xf32>, f32)
    outs(%init : tensor<?x?x?xf32>) {
  ^bb0(%arg0: f32):
    iree_linalg_ext.yield %arg0 : f32
  } -> tensor<?x?x?xf32>

  %barrier = util.optimization_barrier %result : tensor<?x?x?xf32>
  %result_static = tensor.cast %barrier : tensor<?x?x?xf32> to tensor<1x3x4xf32>
  check.expect_almost_eq_const(
      %result_static,
      dense<[[[0.5530, 0.6530, 0.7530, 0.8530],
              [0.6328, 0.7328, 0.8328, 0.9328],
              [0.7011, 0.8011, 0.9011, 1.0011]]]> : tensor<1x3x4xf32>
  ) : tensor<1x3x4xf32>
  return
}
```

```console
$ iree-compile dynamic_attention_3x4.mlir --iree-hal-target-backends=cuda -o /dev/null
#4 ... mlir::iree_compiler::setAttentionReductionConfig(...) compiler/src/iree/compiler/Codegen/LLVMGPU/KernelConfig.cpp:1181:46
#5 ... mlir::iree_compiler::setAttentionVectorDistributionConfig(...) compiler/src/iree/compiler/Codegen/LLVMGPU/KernelConfig.cpp:1428:10
#6 ... mlir::iree_compiler::setVectorDistributionConfig(...) compiler/src/iree/compiler/Codegen/LLVMGPU/KernelConfig.cpp:1464:12
... (exits 136 / SIGFPE)
```

The same `SIGFPE` at `KernelConfig.cpp:1181` occurs with `--iree-hal-target-backends=rocm --iree-rocm-target=gfx942`, and when compiling the full unmodified `tests/e2e/linalg_ext_ops/dynamic_attention.mlir` for `cuda` or `rocm` (`gfx942`).

Controls:
- With `--iree-codegen-llvmgpu-use-vector-distribution=false`, `iree-compile` exits 1 with a clean diagnostic (`error: failed to run translation of source executable to target executable ...`) instead of crashing.
- With `--iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=generic`, `tests/e2e/linalg_ext_ops/dynamic_attention.mlir` exits 0.
- The static test `tests/e2e/linalg_ext_ops/attention.mlir` exits 0 on `rocm --iree-rocm-target=gfx942`.

## Version information

IREE `d7527a5cff72` (2026-12-11) with its llvm-project `d894eac40`, `iree-compile` with assertions, x86_64 Linux. `KernelConfig.cpp` has no commit on `main` since then (looked up on 2026-12-29); I did not build `main`.

## Additional context

In `setVectorDistributionConfig` ([`compiler/src/iree/compiler/Codegen/LLVMGPU/KernelConfig.cpp:1458-1465`](https://github.com/iree-org/iree/blob/d7527a5cff72/compiler/src/iree/compiler/Codegen/LLVMGPU/KernelConfig.cpp#L1458-L1465)), `setAttentionIntrinsicBasedVectorDistributionConfig` returns failure when any innermost K1/K2/N/M dimension is dynamic ([lines 796–801](https://github.com/iree-org/iree/blob/d7527a5cff72/compiler/src/iree/compiler/Codegen/LLVMGPU/KernelConfig.cpp#L796-L801)), and execution falls back to `setAttentionVectorDistributionConfig` -> `setAttentionReductionConfig`.

In `setAttentionReductionConfig` ([`lines 1160–1181`](https://github.com/iree-org/iree/blob/d7527a5cff72/compiler/src/iree/compiler/Codegen/LLVMGPU/KernelConfig.cpp#L1160-L1181)):

```cpp
  bounds[opInfo.getK1Dims().back()] =
      std::ceil(float(bounds[opInfo.getK1Dims().back()]) / seeds.keyVectorSize);
  threadTileSizes[opInfo.getNDims().back()] = seeds.valueVectorSize;
  bounds[opInfo.getNDims().back()] = std::ceil(
      float(bounds[opInfo.getNDims().back()]) / seeds.valueVectorSize);
  ...
  int64_t numK1Vectors = getNumVectors(opInfo.getK1Dims());
  int64_t numK1Tiles = std::ceil(float(numK1Vectors) / seeds.numKeyVectors);

  int64_t k1ThreadSplit =
      std::min(int64_t(llvm::PowerOf2Ceil(numK1Tiles)), targetSubgroupSize);
  int64_t k2ThreadSplit = targetSubgroupSize / k1ThreadSplit;
```

When `bounds[opInfo.getK1Dims().back()]` is `ShapedType::kDynamic` (`INT64_MIN`), dividing it as a `float` produces a large negative number (which also corrupts the `ShapedType::isDynamic` check later in `distributeDimensionsToBasisGreedily` at [line 1133](https://github.com/iree-org/iree/blob/d7527a5cff72/compiler/src/iree/compiler/Codegen/LLVMGPU/KernelConfig.cpp#L1133)). Passing negative `numK1Tiles` to `llvm::PowerOf2Ceil(uint64_t)` wraps into the upper half of `uint64_t` and returns `0`, making `k1ThreadSplit == 0` and triggering integer division by zero at line 1181. (The same unchecked division is done for the innermost `N` dim at line 1163.)

Returning `failure()` when the innermost K1 or N dimension is dynamic (or handling dynamic dims before computing `bounds[...] / vectorSize`) would avoid the `SIGFPE`. I did not build or test a fix.

Related:
- #23277 reported a similar `SIGFPE` on dynamic attention on `llvm-cpu` (different code path, fixed).
- #24213 reported an assertion in `setAttentionReductionConfig` on `rocm/gfx942` for static `head_dim=1` (different cause, closed).

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.
