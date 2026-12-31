> Draft, not filed. F476, high priority.
> High-priority condition 1: a complete upstream integration program passes `--gpu-lower-to-xevm-pipeline` for workgroup-level code, and fails when its accumulator is moved out of the `xegpu.dpas_mx`. Against it: that change was made by hand, the failure is a clean error, and the pipeline was run without the final binary emission. I found nothing that writes an `xegpu.dpas_mx` without accumulator; upstream has it in tests of two later passes.

# [fuzzer-found][mlir][xegpu] xegpu-blocking creates an invalid xegpu.dpas_mx when it unrolls one without accumulator along K

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`dpas_mx.mlir`:
```mlir
gpu.module @test_kernel {
  gpu.func @dpas_mx(%a: vector<8x64xf8E5M2>, %b: vector<64x16xf8E5M2>, %sa: vector<8x2xf8E8M0FNU>, %sb: vector<2x16xf8E8M0FNU>) -> vector<8x16xf32> {
    %0 = xegpu.dpas_mx %a, %b scale_a = %sa scale_b = %sb
        <{layout_a = #xegpu.layout<inst_data = [8, 32]>, layout_b = #xegpu.layout<inst_data = [32, 16]>,
          layout_cd = #xegpu.layout<inst_data = [8, 16]>,
          layout_a_scale = #xegpu.layout<inst_data = [8, 1]>, layout_b_scale = #xegpu.layout<inst_data = [1, 16]>}>
        : (vector<8x64xf8E5M2>, vector<64x16xf8E5M2>, vector<8x2xf8E8M0FNU>, vector<2x16xf8E8M0FNU>) -> vector<8x16xf32>
    gpu.return %0 : vector<8x16xf32>
  }
}
```

Command:
```console
$ mlir-opt dpas_mx.mlir --xegpu-blocking
```

This is reduced from `@dpas_mx` of `mlir/test/Dialect/XeGPU/xegpu-blocking.mlir`, without its accumulator.

The whole pipeline (`--gpu-lower-to-xevm-pipeline="xegpu-op-level=workgroup zebin-chip=cri binary-format=skip"`) fails with the same message on a complete program. `mlir/test/Integration/Dialect/XeGPU/WG/simple_mxfp_gemm_F8.mlir` passes it as it is. It fails if the accumulator is added after the product:
```mlir
%product = xegpu.dpas_mx %a, %b scale_a = %scale_a scale_b = %scale_b
      <{layout_a = #a, layout_b = #b, layout_cd = #c, layout_a_scale = #dpas_a_scale, layout_b_scale = #dpas_b_scale}>
    : (vector<32x512xf8E5M2>, vector<512x32xf8E5M2>, vector<32x16xf8E8M0FNU>, vector<16x32xf8E8M0FNU>) -> vector<32x32xf32>
%new_c_partial = arith.addf %c_partial, %product : vector<32x32xf32>
```

## Expected behaviour

Two `xegpu.dpas_mx`: the first without accumulator, and the second with the result of the first as its accumulator. `xegpu.dpas` without accumulator is unrolled like this.

## Actual behaviour

```
dpas_mx.mlir:3:10: error: 'xegpu.dpas_mx' op operand count (5) does not match with the total size (4) specified in attribute 'operandSegmentSizes'
dpas_mx.mlir:3:10: note: see current operation: %9 = "xegpu.dpas_mx"(%1, %3, %8, %5, %7) <{operandSegmentSizes = array<i32: 1, 1, 0, 1, 1>}> : (vector<8x32xf8E5M2>, vector<32x16xf8E5M2>, vector<8x16xf32>, vector<8x1xf8E8M0FNU>, vector<1x16xf8E8M0FNU>) -> vector<8x16xf32>
```

With a zero accumulator in the input, the pass succeeds. Without accumulator it also succeeds if K is not split.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the high-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/high-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `UnrollDpasMxOp`, `xegpu-blocking dpas_mx`, `xegpu dpas_mx operandSegmentSizes`, `dpas_mx accumulator unroll`, `"does not match with the total size" xegpu` on 2026-12-28; no report of this bug found.
- #254413 is about optional operands in `xegpu-sg-to-lane-distribute`. Here `xegpu-blocking` creates the invalid op before that pass runs.
- PR #195179 (merged 2026-05-06) added the pattern.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observations:**

Without accumulator, `tmpC` is empty for the first tile along K. After that it holds the result of the previous tile and is added to the operands. The new op is still created with the properties of the original op, where the segment of the accumulator has size 0:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/Transforms/XeGPUUnroll.cpp#L515-L537

The accumulator is `Optional` in the definition of the op, and `convert-xegpu-to-xevm` creates a zero accumulator if there is none:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/XeGPUToXeVM/XeGPUToXeVM.cpp#L1697-L1707

**Possible fix direction (not tried):**

Create the op with the builder that takes the operands by name, so that it computes the segment sizes.

</details>
