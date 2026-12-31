> **Draft note (delete before filing).** Draft, not filed. F182, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `--xegpu-propagate-layout=layout-kind=lane` assigns an invalid `lane_layout` whose lane count exceeds the source vector extent, breaking `--xegpu-sg-to-lane-distribute` and `--gpu-lower-to-xevm-pipeline=xegpu-op-level=subgroup`. Hand-written kernel; no upstream producer was found, and the `workgroup` level (which runs `layout-kind=inst` first) clamps the layout and avoids the failure.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][XeGPU] xegpu-propagate-layout (layout-kind=lane) reuses consumer SliceAttr parent for vector.multi_reduction without clamping lane counts to source shape

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`multi-reduction.mlir`:
```mlir
gpu.module @test {
  gpu.func @f(%m: memref<8x16xf32>) kernel {
    %x = arith.constant dense<1.0> : vector<2x8xf32>
    %acc = arith.constant dense<0.0> : vector<8xf32>
    %r = vector.multi_reduction <add>, %x, %acc [0] : vector<2x8xf32> to vector<8xf32>
    %b = vector.broadcast %r : vector<8xf32> to vector<16x8xf32>
    %t = vector.transpose %b, [1, 0] : vector<16x8xf32> to vector<8x16xf32>
    %td = xegpu.create_nd_tdesc %m : memref<8x16xf32> -> !xegpu.tensor_desc<8x16xf32>
    xegpu.store_nd %t, %td[0, 0] : vector<8x16xf32>, !xegpu.tensor_desc<8x16xf32>
    gpu.return
  }
}
```

Commands:
```console
$ mlir-opt multi-reduction.mlir --xevm-attach-target=chip=cri --xegpu-propagate-layout=layout-kind=lane
$ mlir-opt multi-reduction.mlir --xevm-attach-target=chip=cri --xegpu-propagate-layout=layout-kind=lane --xegpu-sg-to-lane-distribute
$ mlir-opt multi-reduction.mlir --gpu-lower-to-xevm-pipeline=xegpu-op-level=subgroup
```

This reproducer is hand-written; `mlir-opt multi-reduction.mlir -o /dev/null` verifies cleanly.

## Expected behaviour

`--xegpu-propagate-layout=layout-kind=lane` should assign a `lane_layout` whose lane count along dimension 0 fits the `vector<2x8xf32>` reduction source (at most 2 lanes, not 16) and insert a `xegpu.convert_layout` if needed, so that `--xegpu-sg-to-lane-distribute` succeeds.

Controls:
- Running `layout-kind=inst` and `--xegpu-blocking` first (`--xevm-attach-target=chip=cri --xegpu-propagate-layout=layout-kind=inst --xegpu-blocking --xegpu-propagate-layout=layout-kind=lane --xegpu-sg-to-lane-distribute`) succeeds with exit code 0, because the `InstData` branch clamps `lane_layout[0]` to `2` and inserts `xegpu.convert_layout`.
- Changing only the reduction source shape from `vector<2x8xf32>` to `vector<16x8xf32>` succeeds under `--xevm-attach-target=chip=cri --xegpu-propagate-layout=layout-kind=lane --xegpu-sg-to-lane-distribute` (exit code 0), and under `--gpu-lower-to-xevm-pipeline=xegpu-op-level=subgroup` lowers all the way to LLVM IR (stopping only at SPIR-V target serialization in a build without the SPIR-V backend).

## Actual behaviour

`--xegpu-propagate-layout=layout-kind=lane` attaches `#xegpu.layout<lane_layout = [16, 1], lane_data = [1, 1], order = [0, 1]>` to the `vector<2x8xf32>` source (16 lanes across an extent of 2):

```mlir
module {
  gpu.module @test [#xevm.target<chip = "cri">] {
    gpu.func @f(%arg0: memref<8x16xf32>) kernel {
      %cst = arith.constant {layout_result_0 = #xegpu.layout<lane_layout = [16, 1], lane_data = [1, 1], order = [0, 1]>} dense<1.000000e+00> : vector<2x8xf32>
      %cst_0 = arith.constant {layout_result_0 = #xegpu.slice<#xegpu.layout<lane_layout = [16, 1], lane_data = [1, 1], order = [0, 1]>, dims = [0]>} dense<0.000000e+00> : vector<8xf32>
      %0 = vector.multi_reduction <add>, %cst, %cst_0 {layout_result_0 = #xegpu.slice<#xegpu.layout<lane_layout = [16, 1], lane_data = [1, 1], order = [0, 1]>, dims = [0]>} [0] : vector<2x8xf32> to vector<8xf32>
      %1 = vector.broadcast %0 {layout_result_0 = #xegpu.layout<lane_layout = [16, 1], lane_data = [1, 1], order = [0, 1]>} : vector<8xf32> to vector<16x8xf32>
      %2 = vector.transpose %1, [1, 0] {layout_result_0 = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>} : vector<16x8xf32> to vector<8x16xf32>
      %3 = xegpu.create_nd_tdesc %arg0 : memref<8x16xf32> -> !xegpu.tensor_desc<8x16xf32, #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>>
      xegpu.store_nd %2, %3[0, 0] <{layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>}> : vector<8x16xf32>, !xegpu.tensor_desc<8x16xf32, #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>>
      gpu.return
    }
  }
}
```

Both `--xegpu-propagate-layout=layout-kind=lane --xegpu-sg-to-lane-distribute` and `--gpu-lower-to-xevm-pipeline=xegpu-op-level=subgroup` then fail legalization:

```
multi-reduction.mlir:3:10: error: failed to legalize operation 'arith.constant' that was explicitly marked illegal: %0 = "arith.constant"() <{value = dense<1.000000e+00> : vector<2x8xf32>}> {layout_result_0 = #xegpu.layout<lane_layout = [16, 1], lane_data = [1, 1], order = [0, 1]>} : () -> vector<2x8xf32>
    %x = arith.constant dense<1.0> : vector<2x8xf32>
         ^
multi-reduction.mlir:3:10: note: see current operation: %0 = "arith.constant"() <{value = dense<1.000000e+00> : vector<2x8xf32>}> {layout_result_0 = #xegpu.layout<lane_layout = [16, 1], lane_data = [1, 1], order = [0, 1]>} : () -> vector<2x8xf32>
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `setupMultiReductionResultLayout` and `multi_reduction lane_layout SliceAttr`, and checked commits to `mlir/lib/Dialect/XeGPU/Transforms/XeGPULayoutImpl.cpp` since 2026-11-16 (including PRs #249263 and #250818) on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

In `xegpu::setupMultiReductionResultLayout`, the `LayoutKind::Lane` branch reuses `consumerParent` verbatim without checking or clamping its `lane_layout` against `srcShape`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/Transforms/XeGPULayoutImpl.cpp#L2941-L2958

The comment at lines 2945–2947 assumes `inst_data` propagation already ran and inserted a `convert_layout`. That assumption does not hold when `--xegpu-propagate-layout=layout-kind=lane` runs directly or inside `--gpu-lower-to-xevm-pipeline=xegpu-op-level=subgroup`, which skips `inst_data` propagation and `--xegpu-blocking`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/GPU/Pipelines/GPUToXeVMPipeline.cpp#L78-L111

By contrast, `computeReductionLaneLayoutAndData` (used by the `LayoutKind::InstData` branch) already handles this exact broadcast-from-smaller-source case by clamping each dimension's reused `laneLayout[i]` to `min(laneLayout[i], max(1, srcShape[i] / laneData[i]))`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/Transforms/XeGPULayoutImpl.cpp#L1522-L1548

**Possible fix direction (not tried):**

In the `LayoutKind::Lane` branch, check that `consumerParent`'s `lane_layout` and `lane_data` divide `srcShape` (or delegate to `computeReductionLaneLayoutAndData` and `buildLaneLayout`, preserving `order` if present) instead of reusing `consumerParent` unconditionally.

</details>
