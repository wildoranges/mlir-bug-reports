> **Draft note (delete before filing).** Draft, not filed. F614, lower priority. I do not plan to file it unless someone asks.
> Lower because upstream only exposes the warp distribution patterns through the test pass `--test-vector-warp-distribute`, it was not reproduced on IREE's `iree-codegen-vector-reduction-to-gpu` without modifying the input to add `translation_info`, no upstream test mixes a broadcast yield and a distributed yield in the same `gpu.warp_execute_on_lane_0` region, and the failure is a clean verifier error.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][GPU][Vector] moveRegionToNewWarpOpAndAppendReturns reuses an already-yielded value without checking its return type, emitting invalid vector.shape_cast

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

Caveats up front:
- Upstream MLIR has no registered non-test pass calling `moveRegionToNewWarpOpAndAppendReturns`; only the test pass `--test-vector-warp-distribute` exercises it upstream. (IREE uses these patterns in `iree-codegen-vector-reduction-to-gpu` and a transform extension, but this input was not reproduced through IREE because `iree-codegen-vector-reduction-to-gpu` requires `translation_info` with workgroup size.)
- No upstream test in `mlir/test/Dialect/Vector/vector-warp-distribute.mlir` yields both a broadcast (whole-vector) result and a distributed result from the same `gpu.warp_execute_on_lane_0` region, and no real program producing this pattern was found. (By code inspection, `WarpOpExtract` in `VectorDistribute.cpp` can itself append an undistributed whole-value yield, though that interaction was not executed.)
- The failure is a clean verifier error (exit 1), not a crash or silent wrong result.
- The reproducer is modified from `@warp_propagate_shape_cast` in `mlir/test/Dialect/Vector/vector-warp-distribute.mlir` by additionally yielding `%2` (broadcast to every lane as `vector<32x4x32xf32>`) alongside `%3` (distributed across 1024 lanes as `vector<4xf32>`).

`both.mlir`:
```mlir
func.func @warp_propagate_shape_cast(%laneid: index, %src: memref<32x4x32xf32>) -> (vector<4xf32>, vector<32x4x32xf32>) {
  %c0 = arith.constant 0 : index
  %cst = arith.constant 0.000000e+00 : f32
  %r:2 = gpu.warp_execute_on_lane_0(%laneid)[1024] -> (vector<4xf32>, vector<32x4x32xf32>) {
    %2 = vector.transfer_read %src[%c0, %c0, %c0], %cst : memref<32x4x32xf32>, vector<32x4x32xf32>
    %3 = vector.shape_cast %2 : vector<32x4x32xf32> to vector<4096xf32>
    gpu.yield %3, %2 : vector<4096xf32>, vector<32x4x32xf32>
  }
  return %r#0, %r#1 : vector<4xf32>, vector<32x4x32xf32>
}
```

Command:
```console
$ mlir-opt both.mlir --test-vector-warp-distribute=propagate-distribution
```

## Expected behaviour

`gpu.warp_execute_on_lane_0` explicitly allows a yielded vector to have the same shape as the warp op's corresponding result type (meaning the whole value is broadcast to all lanes). When `WarpOpShapeCast` calls `moveRegionToNewWarpOpAndAppendReturns` requesting `%2` with distributed return type `vector<1x1x4xf32>`, the helper should not reuse the existing broadcast result of type `vector<32x4x32xf32>`; it should append a new result with the requested type `vector<1x1x4xf32>`.

## Actual behaviour

```
both.mlir:6:10: error: 'vector.shape_cast' op has different number of elements at source (4096) and result (4)
    %3 = vector.shape_cast %2 : vector<32x4x32xf32> to vector<4096xf32>
         ^
both.mlir:6:10: note: see current operation: %3 = "vector.shape_cast"(%2) : (vector<32x4x32xf32>) -> vector<4xf32>
```

With `--verify-each=false`, the pass exits 0 and emits `%3 = "vector.shape_cast"(%2) : (vector<32x4x32xf32>) -> vector<4xf32>`. The unmodified upstream control `@warp_propagate_shape_cast` (which yields only `%3`) exits 0 and produces a `vector<1x1x4xf32>` result cast to `vector<4xf32>`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `moveRegionToNewWarpOpAndAppendReturns`, `WarpOpShapeCast broadcast`, `warp_execute_on_lane_0 shape_cast distribute yield same value`, and checked recent commits to `mlir/lib/Dialect/GPU/Utils/DistributionUtils.cpp` and `mlir/lib/Dialect/Vector/Transforms/VectorDistribute.cpp` on 2026-12-29; no report of this bug found.
- Related PRs: PR #153656 (merged 2025-08-18) introduced `indexLookup` deduplication of yielded values in `moveRegionToNewWarpOpAndAppendReturns`; PR #161647 (merged 2025-10-15) made another fix in the same area.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`moveRegionToNewWarpOpAndAppendReturns` keys `indexLookup` solely by `Value`, ignoring the requested `newReturnTypes` when the value is already yielded:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/GPU/Utils/DistributionUtils.cpp#L63-L80

`WarpOpShapeCast::matchAndRewrite` requests `{oldCastOp.getSource()}` with `{castDistributedType}` (`vector<1x1x4xf32>`), receives the index of the existing `vector<32x4x32xf32>` broadcast result, and passes it directly into `vector::ShapeCastOp::create`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/VectorDistribute.cpp#L1213-L1221

Because `moveRegionToNewWarpOpAndAppendReturns` is called across many patterns in `VectorDistribute.cpp`, other callers that request a different distributed type for an already-yielded value can hit the same mismatch.

**Possible fix direction (not tried):**

Key `indexLookup` by `(Value, Type)` (the yielded value paired with its corresponding warp result type) rather than `Value` alone, so an existing yield is only reused when its return type matches the requested `type`.

</details>
