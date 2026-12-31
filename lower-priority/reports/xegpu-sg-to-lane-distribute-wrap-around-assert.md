> **Draft note (delete before filing).** Draft, not filed. F654, lower priority.
> Lower: this report is only that `xegpu-sg-to-lane-distribute` should fail cleanly instead of asserting on a dialect-accepted wrap-around layout (`8x1` `xegpu.store_nd` with `lane_layout = [1, 16]`, unmodified from upstream `propagate-layout.mlir`). The `8x1` block genuinely cannot be distributed to a 1-D lane-level `store_nd` across 16 lanes; upstream never runs `xegpu-sg-to-lane-distribute` on this test; the layout is hand-written on `store_nd`; the default `workgroup` level of `--gpu-lower-to-xevm-pipeline` errors earlier; and only an assertions-enabled build was tested.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][XeGPU] xegpu-sg-to-lane-distribute asserts in getDistributedVectorType on a dialect-accepted wrap-around layout instead of failing cleanly

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`upstream.mlir` (unmodified `@insert_strided_slice_lane_broadcast_dim` from `mlir/test/Dialect/XeGPU/propagate-layout.mlir:1066`):
```mlir
gpu.module @test {
func.func @insert_strided_slice_lane_broadcast_dim(%arg0: memref<8x1xf32>) {
  %cst_small = arith.constant dense<1.0> : vector<1x1xf32>
  %cst_large = arith.constant dense<0.0> : vector<8x1xf32>
  %insert = vector.insert_strided_slice %cst_small, %cst_large offsets = [0, 0], strides = [1, 1] : vector<1x1xf32> into vector<8x1xf32>
  %tdesc = xegpu.create_nd_tdesc %arg0 : memref<8x1xf32> -> !xegpu.tensor_desc<8x1xf32>
  xegpu.store_nd %insert, %tdesc[0, 0] <{layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>}> : vector<8x1xf32>, !xegpu.tensor_desc<8x1xf32>
  return
}
}
```

Commands:
```console
$ mlir-opt upstream.mlir --pass-pipeline='builtin.module(gpu.module(xegpu-sg-to-lane-distribute))'
$ mlir-opt upstream.mlir --gpu-lower-to-xevm-pipeline='xegpu-op-level=subgroup zebin-chip=cri binary-format=skip'
```

Caveats:
- **This layout cannot actually be distributed to a 1-D lane-level `xegpu.store_nd`** (an 8×1 block cannot be evenly split across 16 lanes without wrap-around). This report only asks for a clean match failure / diagnostic rather than an assertion abort.
- Upstream `propagate-layout.mlir` only runs layout propagation on this test, not `xegpu-sg-to-lane-distribute`.
- The layout `#xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>` is hand-written on `xegpu.store_nd` in the test; no real program was found producing a width-1 `store_nd` with this layout.
- Running `--gpu-lower-to-xevm-pipeline` with its default `workgroup` level (`--gpu-lower-to-xevm-pipeline='zebin-chip=cri binary-format=skip'`) stops earlier with a normal error (`Unable to determine the number of subgroups for the operation`, exit 1); `xegpu-op-level=subgroup` is needed to reach the assertion.
- Only tested on an assertions-enabled build. (By source inspection, without assertions `tensorSize / sgSize` evaluates to `8 / 16 = 0` and constructs an invalid 0-element vector type.)

## Expected behaviour

`StoreNdOp::verify` and `TensorDescType::verify` accept `8x1` with `lane_layout = [1, 16], lane_data = [1, 1]` via `computeDistributedShape`'s wrap-around rule (`dim == lane_data[1] == 1`). When `xegpu::getDistributedVectorType(xegpu::TensorDescType)` encounters a wrap-around dimension that is not divisible by `laneDim * laneDataDim`, it should return `failure()` (its return type is `FailureOr<VectorType>`), allowing `SgToLaneStoreNd::matchAndRewrite` to emit its existing clean failure diagnostic (`"unable to compute lane vector type for StoreNdOp value from tensor descriptor"`), rather than aborting with an assertion.

On a divisible `8x16` `store_nd` (e.g. `@gemm` from `mlir/test/Dialect/XeGPU/sg-to-lane-distribute.mlir`), both `--pass-pipeline='builtin.module(xevm-attach-target{chip=cri},gpu.module(xegpu-sg-to-lane-distribute))'` and `--gpu-lower-to-xevm-pipeline='xegpu-op-level=subgroup zebin-chip=cri binary-format=skip'` succeed (exit 0).

## Actual behaviour

Both commands (as well as attaching a target first, running `xegpu-propagate-layout{layout-kind=lane}` first, passing `--verify-each=false`, or using `zebin-chip=pvc`) abort with an assertion failure (exit 134):
```
XeGPUUtils.cpp:67: FailureOr<VectorType> mlir::xegpu::getDistributedVectorType(xegpu::TensorDescType): Assertion `(tdescDim % (laneDim * laneDataDim) == 0) && "tensor descriptor shape is not distributable"' failed.
```

Relevant stack frames:
```
mlir::xegpu::getDistributedVectorType(mlir::xegpu::TensorDescType) XeGPUUtils.cpp
(anonymous namespace)::SgToLaneStoreNd::matchAndRewrite(...) XeGPUSgToLaneDistribute.cpp:214
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched `llvm/llvm-project` issues and PRs for `"tensor descriptor shape is not distributable"` and `getDistributedVectorType xegpu`, and checked commits to `mlir/lib/Dialect/XeGPU/Utils/XeGPUUtils.cpp` since 2026-12-12 on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The dialect verifiers (`StoreNdOp::verify` and `TensorDescType::verify`) validate layouts via `isDistributable` -> `computeDistributedShape`, which explicitly permits wrap-around dimensions where `dim == subShape[i]` (`1 == 1` here):

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/XeGPU/IR/XeGPUAttrs.td#L347-L363
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/IR/XeGPUOps.cpp#L536-L540
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/IR/XeGPUDialect.cpp#L1822-L1832

However, `xegpu::getDistributedVectorType(xegpu::TensorDescType)` asserts strict divisibility in every dimension instead of returning `failure()`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/Utils/XeGPUUtils.cpp#L44-L74

`SgToLaneStoreNd::matchAndRewrite` already handles a `failure()` return cleanly with `rewriter.notifyMatchFailure` (and `SgToLaneLoadNd` has the same structure at lines 164–170, by source inspection), but the assertion aborts before reaching it:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/Transforms/XeGPUSgToLaneDistribute.cpp#L212-L218

**Possible fix direction (not tried):**

Replace the `assert((tdescDim % (laneDim * laneDataDim) == 0) && ...)` at `XeGPUUtils.cpp:66-67` with `if (tdescDim % (laneDim * laneDataDim) != 0) return failure();` so callers' existing `notifyMatchFailure` paths handle non-divisible wrap-around layouts cleanly.

</details>
