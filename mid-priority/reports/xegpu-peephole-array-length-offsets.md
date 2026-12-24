> **Draft note (delete before filing).** F253, mid priority. Not filed. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: the pass is part of gpu-lower-to-xevm-pipeline, but the input has explicit layouts and I found no producer. Four 16-wide f16 blocks are 128 bytes per row, probably more than one hardware 2D block load can do (not checked); narrow.mlir is only 32 bytes. The crash is new.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][XeGPU] xegpu-optimize-peephole computes wrong offsets for transposed block loads with array_length > 2, and crashes when a block is narrower than the packed load

## LLVM version and environment

- Commit: `4c1d8c919dca9542fa703245445f8c8523a44d61` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`repro.mlir`, like `@array_length` of `mlir/test/Dialect/XeGPU/peephole-optimize.mlir` but with four blocks instead of two:
```mlir
#b = #xegpu.layout<lane_layout = [16, 1], lane_data = [1, 2], order = [0, 1]>
#bt = #xegpu.layout<lane_layout = [1, 16], lane_data = [2, 1]>
#desc = #xegpu.block_tdesc_attr<array_length = 4 : i64>
gpu.module @kernel {
  gpu.func @load(%src: memref<256x512xf16>, %x: index) -> (vector<16x32xf16>, vector<16x32xf16>, vector<16x32xf16>, vector<16x32xf16>) {
    %c0 = arith.constant 0 : index
    %d = xegpu.create_nd_tdesc %src : memref<256x512xf16> -> !xegpu.tensor_desc<32x16xf16, #b, #desc>
    %v = xegpu.load_nd %d[%c0, %x] <{layout = #b}> : !xegpu.tensor_desc<32x16xf16, #b, #desc> -> vector<4x32x16xf16>
    %b0 = vector.extract %v[0] {layout_result_0 = #b} : vector<32x16xf16> from vector<4x32x16xf16>
    %b1 = vector.extract %v[1] {layout_result_0 = #b} : vector<32x16xf16> from vector<4x32x16xf16>
    %b2 = vector.extract %v[2] {layout_result_0 = #b} : vector<32x16xf16> from vector<4x32x16xf16>
    %b3 = vector.extract %v[3] {layout_result_0 = #b} : vector<32x16xf16> from vector<4x32x16xf16>
    %t0 = vector.transpose %b0, [1, 0] {layout_result_0 = #bt} : vector<32x16xf16> to vector<16x32xf16>
    %t1 = vector.transpose %b1, [1, 0] {layout_result_0 = #bt} : vector<32x16xf16> to vector<16x32xf16>
    %t2 = vector.transpose %b2, [1, 0] {layout_result_0 = #bt} : vector<32x16xf16> to vector<16x32xf16>
    %t3 = vector.transpose %b3, [1, 0] {layout_result_0 = #bt} : vector<32x16xf16> to vector<16x32xf16>
    gpu.return %t0, %t1, %t2, %t3 : vector<16x32xf16>, vector<16x32xf16>, vector<16x32xf16>, vector<16x32xf16>
  }
}
```

`narrow.mlir`, two blocks of width 8:
```mlir
#b = #xegpu.layout<lane_layout = [16, 1], lane_data = [1, 2], order = [0, 1]>
#bt = #xegpu.layout<lane_layout = [1, 16], lane_data = [2, 1]>
#desc = #xegpu.block_tdesc_attr<array_length = 2 : i64>
gpu.module @kernel {
  gpu.func @load(%src: memref<256x256xf16>, %x: index) -> (vector<8x16xf16>, vector<8x16xf16>) {
    %c0 = arith.constant 0 : index
    %d = xegpu.create_nd_tdesc %src : memref<256x256xf16> -> !xegpu.tensor_desc<16x8xf16, #b, #desc>
    %v = xegpu.load_nd %d[%c0, %x] <{layout = #b}> : !xegpu.tensor_desc<16x8xf16, #b, #desc> -> vector<2x16x8xf16>
    %b0 = vector.extract %v[0] {layout_result_0 = #b} : vector<16x8xf16> from vector<2x16x8xf16>
    %b1 = vector.extract %v[1] {layout_result_0 = #b} : vector<16x8xf16> from vector<2x16x8xf16>
    %t0 = vector.transpose %b0, [1, 0] {layout_result_0 = #bt} : vector<16x8xf16> to vector<8x16xf16>
    %t1 = vector.transpose %b1, [1, 0] {layout_result_0 = #bt} : vector<16x8xf16> to vector<8x16xf16>
    gpu.return %t0, %t1 : vector<8x16xf16>, vector<8x16xf16>
  }
}
```

I ran the commands shown here and below on the commit above.

## Expected behaviour

The blocks are horizontally consecutive and 16 `f16` wide, which is 8 `i32` after the pass packs them. Their offsets should be +0, +8, +16 and +24. `narrow.mlir` should be converted or left alone.

## Actual behaviour

The offsets are +0, +8, +24 and +48 (`%2` is the start), so blocks 2 and 3 are loaded from the wrong place:

```console
$ mlir-opt repro.mlir --xevm-attach-target='module=.* chip=pvc' --xegpu-optimize-peephole --canonicalize --cse
# (excerpt of the output)
      %8 = arith.addi %2, %c8 : index
      %14 = arith.addi %2, %c24 : index
      %20 = arith.addi %2, %c48 : index
```

With two blocks, as in the upstream test, the offsets are right. `narrow.mlir` aborts:

```console
$ mlir-opt narrow.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt narrow.mlir --xevm-attach-target='module=.* chip=pvc' --xegpu-optimize-peephole --canonicalize --cse
...
#12 ... (anonymous namespace)::generateLoads(mlir::ConversionPatternRewriter&, mlir::detail::TypedValue<mlir::VectorType>, llvm::SmallVector<mlir::OpFoldResult, 6u>, mlir::detail::TypedValue<mlir::xegpu::TensorDescType>, mlir::xegpu::LoadNdOp) XeGPUPeepHoleOptimizer.cpp:0:0
#13 ... (anonymous namespace)::XeGPULoadNdDescOpPattern::matchAndRewrite(mlir::xegpu::LoadNdOp, mlir::xegpu::LoadNdOpAdaptor, mlir::ConversionPatternRewriter&) const XeGPUPeepHoleOptimizer.cpp:398:17
```

I read the offsets from the IR; I have not run it on an Intel GPU.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `XeGPUPeepHoleOptimizer`, `xegpu-optimize-peephole`, `xegpu array_length transpose`, `xegpu peephole transpose offsets`, `XeGPULoadNdDescOpPattern` on 2026-12-22; no report of this bug found.

## AI Declaration

This testcase was generated by an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The loop adds `i * width` to an offset that already contains the previous additions:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/XeGPU/Transforms/XeGPUPeepHoleOptimizer.cpp#L383-L397

The crash has another cause. From reading the code, the new descriptor is chosen for the width of all blocks together, while the loads are generated per block, so `computeShapeRatio` has no result and `.value()` aborts:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/XeGPU/Transforms/XeGPUPeepHoleOptimizer.cpp#L110-L114

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/XeGPU/Transforms/XeGPUPeepHoleOptimizer.cpp#L209-L213

**Possible fix direction (hypothesis):**

Compute each offset from the original one, and choose the supported width per block.

</details>
