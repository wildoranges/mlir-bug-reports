# [fuzzer-found][mlir][XeGPU] xegpu-sg-to-lane-distribute casts the optional accumulator operand and optional layout attributes without checking them (segfault in gpu-lower-to-xevm-pipeline on an xegpu.dpas without accumulator)

## LLVM version and environment

- Commit: `9c9fd7bb3d833bb2d52531da7a324b8a7166ffac` (2026-12-19)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`repro.mlir`, a subgroup-level GEMM tile whose `xegpu.dpas` has no accumulator (the accumulator is optional and is omitted in upstream tests such as `test/Dialect/XeGPU/propagate-layout.mlir` and `propagate-layout-subgroup.mlir`):
```mlir
gpu.module @test {
  gpu.func @dpas(%a: memref<8x16xf16>, %b: memref<16x16xf16>, %c: memref<8x16xf32>) kernel {
    %ta = xegpu.create_nd_tdesc %a : memref<8x16xf16> -> !xegpu.tensor_desc<8x16xf16>
    %tb = xegpu.create_nd_tdesc %b : memref<16x16xf16> -> !xegpu.tensor_desc<16x16xf16>
    %tc = xegpu.create_nd_tdesc %c : memref<8x16xf32> -> !xegpu.tensor_desc<8x16xf32>
    %va = xegpu.load_nd %ta[0, 0] : !xegpu.tensor_desc<8x16xf16> -> vector<8x16xf16>
    %vb = xegpu.load_nd %tb[0, 0] : !xegpu.tensor_desc<16x16xf16> -> vector<16x16xf16>
    %d = xegpu.dpas %va, %vb : vector<8x16xf16>, vector<16x16xf16> -> vector<8x16xf32>
    xegpu.store_nd %d, %tc[0, 0] : vector<8x16xf32>, !xegpu.tensor_desc<8x16xf32>
    gpu.return
  }
}
```

`control.mlir` is the same kernel with an accumulator loaded from `%c` (the shape of `test/Integration/Dialect/XeGPU/SG/simple_gemm.mlir`).

`repro2.mlir`, an `xegpu.dpas_mx` with `scale_a` but without `layout_a_scale` (all layout attributes are optional):
```mlir
gpu.module @xevm_module [#xevm.target<chip = "cri">] {
  gpu.func @dpas_mx(%out: memref<8x16xf32>) {
    %A = arith.constant dense<3.> : vector<8x16xf8E4M3FN>
    %B = arith.constant dense<3.> : vector<16x16xf8E4M3FN>
    %scale_A = arith.constant dense<1.> : vector<8x2xf8E8M0FNU>
    %scale_B = arith.constant dense<0.5> : vector<2x16xf8E8M0FNU>
    %d = xegpu.dpas_mx %A, %B scale_a = %scale_A scale_b = %scale_B
      <{layout_a = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>,
        layout_b = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>,
        layout_cd = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>,
        layout_b_scale = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>}>
      : (vector<8x16xf8E4M3FN>, vector<16x16xf8E4M3FN>, vector<8x2xf8E8M0FNU>, vector<2x16xf8E8M0FNU>) -> vector<8x16xf32>
    %t = xegpu.create_nd_tdesc %out : memref<8x16xf32> -> !xegpu.tensor_desc<8x16xf32>
    xegpu.store_nd %d, %t[0, 0] <{layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>}>
      : vector<8x16xf32>, !xegpu.tensor_desc<8x16xf32>
    gpu.return
  }
}
```

Commands:
```console
$ mlir-opt repro.mlir -o /dev/null && echo verifies
$ mlir-opt repro.mlir --gpu-lower-to-xevm-pipeline="xegpu-op-level=subgroup binary-format=skip"
$ mlir-opt control.mlir --gpu-lower-to-xevm-pipeline="xegpu-op-level=subgroup binary-format=skip"
$ mlir-opt repro2.mlir --xegpu-sg-to-lane-distribute
```

`binary-format=skip` only stops the pipeline before `gpu-module-to-binary`, which needs the SPIR-V target. I ran these commands on the commit above.

## Expected behaviour

The upstream pipeline that the XeGPU subgroup-level integration tests use should lower a `xegpu.dpas` without accumulator like it lowers one with accumulator (or reject it with a diagnostic). `xegpu-sg-to-lane-distribute` should not dereference absent optional operands or attributes.

## Actual behaviour

`control.mlir` goes through the whole pipeline; `repro.mlir` crashes with a segmentation fault (exit code 139) in `SgToLaneDpas`, and `repro2.mlir` in `SgToLaneDpasMx`:

```console
$ mlir-opt repro.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt repro.mlir '--gpu-lower-to-xevm-pipeline=xegpu-op-level=subgroup binary-format=skip'
...
#12 ... decltype(auto) llvm::cast<mlir::detail::TypedValue<mlir::VectorType>, mlir::Value>(mlir::Value const&) Casting.h:561:3
#13 ... (anonymous namespace)::SgToLaneDpas::matchAndRewrite(mlir::xegpu::DpasOp, mlir::xegpu::DpasOpAdaptor, mlir::ConversionPatternRewriter&) const XeGPUSgToLaneDistribute.cpp:303:9
#14 ... llvm::LogicalResult mlir::ConversionPattern::dispatchTo1To1<mlir::OpConversionPattern<mlir::xegpu::DpasOp>, mlir::xegpu::DpasOp>(mlir::OpConversionPattern<ml... DialectConversion.h:1070:15
#15 ... mlir::OpConversionPattern<mlir::xegpu::DpasOp>::matchAndRewrite(mlir::Operation*, llvm::ArrayRef<mlir::ValueRange>, mlir::ConversionPatternRewriter&) const DialectConversion.h:715:3
...
#35 ... (anonymous namespace)::XeGPUSgToLaneDistributePass::runOnOperation() XeGPUSgToLaneDistribute.cpp:2761:13
$ mlir-opt control.mlir '--gpu-lower-to-xevm-pipeline=xegpu-op-level=subgroup binary-format=skip'
(module printed, omitted here)
$ echo $?
0
$ mlir-opt repro2.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt repro2.mlir --xegpu-sg-to-lane-distribute
...
#9 ... decltype(auto) llvm::cast<mlir::xegpu::LayoutAttr, mlir::xegpu::DistributeLayoutAttr>(mlir::xegpu::DistributeLayoutAttr const&) Casting.h:561:3
#10 ... (anonymous namespace)::SgToLaneDpasMx::matchAndRewrite(mlir::xegpu::DpasMxOp, mlir::xegpu::DpasMxOpAdaptor, mlir::ConversionPatternRewriter&) const XeGPUSgToLaneDistribute.cpp:2627:27
#11 ... llvm::LogicalResult mlir::ConversionPattern::dispatchTo1To1<mlir::OpConversionPattern<mlir::xegpu::DpasMxOp>, mlir::xegpu::DpasMxOp>(mlir::OpConversionPatter... DialectConversion.h:1070:15
...
#32 ... (anonymous namespace)::XeGPUSgToLaneDistributePass::runOnOperation() XeGPUSgToLaneDistribute.cpp:2761:13
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: Searched open and closed `llvm/llvm-project` issues and PRs for `SgToLaneDpas`, `SgToLaneDpasMx`, `xegpu-sg-to-lane-distribute crash`, and `xegpu.dpas` without accumulator on 2026-12-19; no duplicate found.

## AI Declaration

This testcase was generated by an automated MLIR testing tool that I am developing; some of its steps use AI. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observations:**

`SgToLaneDpas::matchAndRewrite` casts `adaptor.getAcc()` to `TypedValue<VectorType>` unconditionally; with no accumulator the value is null and `cast` dereferences it:

https://github.com/llvm/llvm-project/blob/9c9fd7bb3d833bb2d52531da7a324b8a7166ffac/mlir/lib/Dialect/XeGPU/Transforms/XeGPUSgToLaneDistribute.cpp#L296-L306

`SgToLaneDpasMx` in the same file already guards the accumulator with `op.getAcc() ? ... : nullptr`, and downstream `DpasToXeVMPattern` already handles a null accumulator by materializing a zero constant:

https://github.com/llvm/llvm-project/blob/9c9fd7bb3d833bb2d52531da7a324b8a7166ffac/mlir/lib/Dialect/XeGPU/Transforms/XeGPUSgToLaneDistribute.cpp#L2685-L2690

https://github.com/llvm/llvm-project/blob/9c9fd7bb3d833bb2d52531da7a324b8a7166ffac/mlir/lib/Conversion/XeGPUToXeVM/XeGPUToXeVM.cpp#L1562-L1572

Both patterns also use `cast<xegpu::LayoutAttr>` on optional `layout_a`, `layout_b`, and `layout_cd` attributes before testing them for null, making those null checks dead code (a null attribute already crashes inside `cast`):

https://github.com/llvm/llvm-project/blob/9c9fd7bb3d833bb2d52531da7a324b8a7166ffac/mlir/lib/Dialect/XeGPU/Transforms/XeGPUSgToLaneDistribute.cpp#L242-L246

https://github.com/llvm/llvm-project/blob/9c9fd7bb3d833bb2d52531da7a324b8a7166ffac/mlir/lib/Dialect/XeGPU/Transforms/XeGPUSgToLaneDistribute.cpp#L2610-L2615

In addition, `SgToLaneDpasMx` casts `layout_a_scale` (line 2627) and `layout_b_scale` (line 2636) with `cast<xegpu::LayoutAttr>` with no null check at all (`repro2.mlir` crashes at line 2627), and passes the result straight into `xegpu::getDistributedVectorType(VectorType, LayoutAttr)`, which dereferences `layout` unconditionally:

https://github.com/llvm/llvm-project/blob/9c9fd7bb3d833bb2d52531da7a324b8a7166ffac/mlir/lib/Dialect/XeGPU/Transforms/XeGPUSgToLaneDistribute.cpp#L2625-L2643

https://github.com/llvm/llvm-project/blob/9c9fd7bb3d833bb2d52531da7a324b8a7166ffac/mlir/lib/Dialect/XeGPU/Utils/XeGPUUtils.cpp#L77-L92

In the pipeline run (`repro.mlir`), the crash is at line 303 after the layout casts at lines 242–244 succeed, confirming that `xegpu-propagate-layout` attached all three layouts to the accumulator-less `xegpu.dpas` without a diagnostic.

**Possible fix direction (hypothesis):**

Create the lane-level `xegpu.dpas` without accumulator when `op.getAcc()` is null (as `SgToLaneDpasMx` does), replace `cast<xegpu::LayoutAttr>` with `dyn_cast_if_present<xegpu::LayoutAttr>` on `layout_a`/`layout_b`/`layout_cd` so the existing null checks return a match failure, and use `dyn_cast_if_present<xegpu::LayoutAttr>` with explicit null checks (returning `notifyMatchFailure`) for `layout_a_scale` and `layout_b_scale`.

</details>
