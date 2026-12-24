> **Draft note (delete before filing).** F137, high priority. Not filed. Per [#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15) of the campaign thread, a batch of high-priority bugs is signed off in the thread before it is filed.

# [fuzzer-found][mlir][XeGPU] convert-xegpu-to-xevm casts the converted result of a one-element xegpu.dpas_mx to VectorType, but the type converter makes it a scalar (assertion in gpu-lower-to-xevm-pipeline on an M = 1 subgroup dpas_mx)

## LLVM version and environment

- Commit: `9c9fd7bb3d833bb2d52531da7a324b8a7166ffac` (2026-12-19)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`repro.mlir`, a subgroup-level `xegpu.dpas_mx` kernel with `M = 1` (single-row GEMV / decode tile), which `xegpu-sg-to-lane-distribute` distributes across 16 lanes to a `vector<1xf32>` per lane:
```mlir
gpu.module @xevm_module {
  gpu.func @dpas_mx_m1(%out: memref<1x16xf32>) kernel {
    %A = arith.constant dense<3.> : vector<1x64xf8E4M3FN>
    %B = arith.constant dense<3.> : vector<64x16xf8E4M3FN>
    %sa = arith.constant dense<1.> : vector<1x2xf8E8M0FNU>
    %sb = arith.constant dense<0.5> : vector<2x16xf8E8M0FNU>
    %d = xegpu.dpas_mx %A, %B scale_a = %sa scale_b = %sb
      : (vector<1x64xf8E4M3FN>, vector<64x16xf8E4M3FN>, vector<1x2xf8E8M0FNU>, vector<2x16xf8E8M0FNU>) -> vector<1x16xf32>
    %t = xegpu.create_nd_tdesc %out : memref<1x16xf32> -> !xegpu.tensor_desc<1x16xf32>
    xegpu.store_nd %d, %t[0, 0] : vector<1x16xf32>, !xegpu.tensor_desc<1x16xf32>
    gpu.return
  }
}
```

`repro_lane.mlir`, the minimized lane-level `xegpu.dpas_mx` with a one-element result:
```mlir
gpu.module @dpas_mx_m1 [#xevm.target<chip = "cri">] {
  gpu.func @dpas_mx_m1(%a: vector<16xf8E5M2>, %b: vector<32xf8E5M2>, %sa: vector<1xf8E8M0FNU>, %sb: vector<1xf8E8M0FNU>) kernel {
    %res = xegpu.dpas_mx %a, %b scale_a = %sa scale_b = %sb
        : (vector<16xf8E5M2>, vector<32xf8E5M2>, vector<1xf8E8M0FNU>, vector<1xf8E8M0FNU>) -> vector<1xf32>
    gpu.return
  }
}
```

Commands:
```console
$ mlir-opt repro.mlir -o /dev/null && echo verifies
$ mlir-opt repro.mlir --gpu-lower-to-xevm-pipeline="xegpu-op-level=subgroup zebin-chip=cri binary-format=skip"
$ mlir-opt repro_lane.mlir -o /dev/null && echo verifies
$ mlir-opt repro_lane.mlir --convert-xegpu-to-xevm
```

I ran these commands on the commit above. `binary-format=skip` only stops the pipeline before `gpu-module-to-binary`.

**Controls.** Both closely related kernels pass the exact same upstream pipeline (`exit 0`) on the commit above: (1) `repro.mlir` with `M = 8` (`vector<8x64xf8E4M3FN>`, `vector<8x2xf8E8M0FNU>`, `vector<8x16xf32>`), and (2) an `M = 1` subgroup `xegpu.dpas` kernel (`vector<1x16xf16> x vector<16x16xf16> + vector<1x16xf32> -> vector<1x16xf32>`).

## Expected behaviour

An `M = 1` subgroup `xegpu.dpas_mx` (split across 16 lanes to `vector<1xf32>` per lane) is valid and supported for non-MX `xegpu.dpas` in the same pipeline. `convert-xegpu-to-xevm` should handle the scalar that its type converter produces for one-element vectors (or fail to match); it should not assert.

## Actual behaviour

Both runs abort in `DpasMxToXeVMPattern` on `cast<VectorType>` of a non-vector type (`f32`):

```console
$ mlir-opt repro.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt repro.mlir '--gpu-lower-to-xevm-pipeline=xegpu-op-level=subgroup zebin-chip=cri binary-format=skip'
mlir-opt: .../llvm/include/llvm/Support/Casting.h:561: decltype(auto) llvm::cast(const From &) [To = mlir::VectorType, From = mlir::Type]: Assertion `isa<To>(Val) && "cast<Ty>() argument of incompatible type!"' failed.
...
#11 ... (anonymous namespace)::DpasMxToXeVMPattern::matchAndRewrite(mlir::xegpu::DpasMxOp, mlir::xegpu::DpasMxOpAdaptor, mlir::ConversionPatternRewriter&) const XeGPUToXeVM.cpp:0:0
#12 ... llvm::LogicalResult mlir::ConversionPattern::dispatchTo1To1<mlir::OpConversionPattern<mlir::xegpu::DpasMxOp>, mlir::xegpu::DpasMxOp>(mlir::OpConversionPatter... DialectConversion.h:1070:15
#13 ... mlir::OpConversionPattern<mlir::xegpu::DpasMxOp>::matchAndRewrite(mlir::Operation*, llvm::ArrayRef<mlir::ValueRange>, mlir::ConversionPatternRewriter&) const DialectConversion.h:715:3
...
#33 ... (anonymous namespace)::ConvertXeGPUToXeVMPass::runOnOperation() XeGPUToXeVM.cpp:2619:16
$ mlir-opt repro_lane.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt repro_lane.mlir --convert-xegpu-to-xevm
mlir-opt: .../llvm/include/llvm/Support/Casting.h:561: decltype(auto) llvm::cast(const From &) [To = mlir::VectorType, From = mlir::Type]: Assertion `isa<To>(Val) && "cast<Ty>() argument of incompatible type!"' failed.
...
#11 ... (anonymous namespace)::DpasMxToXeVMPattern::matchAndRewrite(mlir::xegpu::DpasMxOp, mlir::xegpu::DpasMxOpAdaptor, mlir::ConversionPatternRewriter&) const XeGPUToXeVM.cpp:0:0
#12 ... llvm::LogicalResult mlir::ConversionPattern::dispatchTo1To1<mlir::OpConversionPattern<mlir::xegpu::DpasMxOp>, mlir::xegpu::DpasMxOp>(mlir::OpConversionPatter... DialectConversion.h:1070:15
#13 ... mlir::OpConversionPattern<mlir::xegpu::DpasMxOp>::matchAndRewrite(mlir::Operation*, llvm::ArrayRef<mlir::ValueRange>, mlir::ConversionPatternRewriter&) const DialectConversion.h:715:3
#14 ... mlir::ConversionPattern::matchAndRewrite(mlir::Operation*, mlir::PatternRewriter&) const DialectConversion.cpp:2488:10
...
#33 ... (anonymous namespace)::ConvertXeGPUToXeVMPass::runOnOperation() XeGPUToXeVM.cpp:2619:16
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: Searched open and closed `llvm/llvm-project` issues and PRs for `DpasMxToXeVMPattern`, `dpas_mx`, `mma_mx scale` and `dpas_mx one element` on 2026-12-19; no duplicate found.
- Same pattern (lower priority): the missing-scale segfault (F138) and the missing element-type check (F196) in `DpasMxToXeVMPattern`.

## AI Declaration

This testcase was generated by an automated MLIR testing tool that I am developing; some of its steps use AI. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observations:**

The XeGPU-to-XeVM type converter turns any vector with a single element into its scalar element type:

https://github.com/llvm/llvm-project/blob/9c9fd7bb3d833bb2d52531da7a324b8a7166ffac/mlir/lib/Conversion/XeGPUToXeVM/XeGPUToXeVM.cpp#L2357-L2366

`DpasMxToXeVMPattern` then unconditionally casts the converted result type (and later the converted A and B operand types) to `VectorType`:

https://github.com/llvm/llvm-project/blob/9c9fd7bb3d833bb2d52531da7a324b8a7166ffac/mlir/lib/Conversion/XeGPUToXeVM/XeGPUToXeVM.cpp#L1674-L1675

https://github.com/llvm/llvm-project/blob/9c9fd7bb3d833bb2d52531da7a324b8a7166ffac/mlir/lib/Conversion/XeGPUToXeVM/XeGPUToXeVM.cpp#L1701-L1704

An input whose A operand has one element (`vector<1xf4E2M1FN>`) aborts with the same assertion on the commit above.

**Possible fix direction (hypothesis):**

Handle scalarized one-element types for the result, A, and B operands in `DpasMxToXeVMPattern` (e.g., querying `op.getType()`/`op.getA().getType()`/`op.getB().getType()` or rebuilding a one-element vector before creating `xevm.mma_mx` and extracting back to the converted scalar result type).

</details>
