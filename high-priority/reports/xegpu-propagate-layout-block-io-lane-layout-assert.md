> **Draft note (delete before filing).** Draft, not filed. F501, high priority.
> High: `gpu-lower-to-xevm-pipeline` aborts on a plain vector kernel; `convert-vector-to-xegpu` writes the block access that triggers it. Against it: a 24-wide `f16` store has no 16-wide block to map to, so the fixed pass should reject it with a message; the kernel that fails with default options is hand-written.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][XeGPU] xegpu-propagate-layout asserts on a 2D block access that is wider than 16 elements and not a multiple of 16 (gpu-lower-to-xevm-pipeline aborts)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`store.mlir`:
```mlir
gpu.module @kernels {
  gpu.func @fill(%dst: memref<16x24xf16>) kernel {
    %cst = arith.constant dense<0.0> : vector<16x24xf16>
    %d = xegpu.create_nd_tdesc %dst : memref<16x24xf16> -> !xegpu.tensor_desc<16x24xf16>
    xegpu.store_nd %cst, %d[0, 0] <{layout = #xegpu.layout<sg_layout = [2, 4], sg_data = [8, 24]>}> : vector<16x24xf16>, !xegpu.tensor_desc<16x24xf16>
    gpu.return
  }
}
```

Command:
```console
$ mlir-opt store.mlir --gpu-lower-to-xevm-pipeline='zebin-chip=pvc binary-format=skip'
```

## Expected behaviour

A diagnostic, because no 2D block store is 24 elements wide. With a width of 8 (`sg_data = [8, 8]`), which has no block either, the same command ends with `error: Failed to determine required layout for store_nd.`; #214875 made the pass report such ops. With 32 (`sg_data = [8, 32]`), it succeeds.

## Actual behaviour

```
Assertion `instShape[i] % laneProduct == 0 && "lane_layout * lane_data must evenly divide the inst shape"' failed.
```

The pass alone asserts on an `8x24` `store_nd` or `load_nd` without any layout, with `layout-kind=lane` and `layout-kind=inst`, in a module with `#xevm.target<chip = "pvc">`.

A kernel without any XeGPU op or layout gets there too. `convert-vector-to-xegpu` turns `vector.load` and `vector.store` of `vector<32x24xf32>` into `xegpu.load_nd` and `xegpu.store_nd` of the same shape, and the layout propagation asserts:

`vector-store.mlir`:
```mlir
gpu.module @kernels {
  gpu.func @copy(%src: memref<32x24xf32>, %dst: memref<32x24xf32>) kernel attributes {known_block_size = array<i32: 64, 1, 1>} {
    %c0 = arith.constant 0 : index
    %v = vector.load %src[%c0, %c0] : memref<32x24xf32>, vector<32x24xf32>
    vector.store %v, %dst[%c0, %c0] : memref<32x24xf32>, vector<32x24xf32>
    gpu.return
  }
}
```
```console
$ mlir-opt vector-store.mlir --gpu-lower-to-xevm-pipeline='zebin-chip=pvc binary-format=skip enable-vector-to-xegpu=true'
```

With `32x32` instead of `32x24` it compiles.

The upstream test function `@shape_cast_collapse_replicated_uneven` (`mlir/test/Dialect/XeGPU/propagate-layout-subgroup.mlir`) reaches the same assertion through the same pipeline with `enable-vector-to-xegpu=true`: `xegpu-wg-to-sg-distribute` hands on the `sg_data = [8, 24]` of the test as an `8x24` `store_nd`, and the next layout propagation asserts on it.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the high-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/high-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `compute2DBlockIOLaneLayout`, the assertion message, `setupStoreNdAnchorLayout`, `xegpu-propagate-layout store_nd assert lane layout 2D block`, `gpu-lower-to-xevm-pipeline XeGPU crash propagate layout not divisible` on 2026-12-28; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The default lane layout is `min(subgroupSize, width / lane_data)`, which is 16 for a width of 24, and the function then asserts that it divides the width:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/Transforms/XeGPULayoutImpl.cpp#L1402-L1418

**Possible fix direction (not tried):**

Return no layout when the 16 lanes do not divide the shape, so that the caller reports it, as it does for a width of 8.

</details>
