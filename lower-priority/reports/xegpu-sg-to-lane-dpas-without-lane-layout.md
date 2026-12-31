> Draft, not filed. I do not plan to file it unless someone asks. F478.
> Lower because the pass needs `lane_layout`, so only a clean error is missing, and because `--gpu-lower-to-xevm-pipeline` runs `xegpu-propagate-layout` before it, which adds `lane_layout`.
> [#254413](https://github.com/llvm/llvm-project/issues/254413) (ours, open) is about other missing checks in the same two patterns. This one could be a comment there.

# [fuzzer-found][mlir][xegpu] xegpu-sg-to-lane-distribute asserts on xegpu.dpas and xegpu.dpas_mx whose layouts have no lane_layout

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`dpas.mlir`:
```mlir
gpu.module @test {
  gpu.func @dpas(%a: vector<8x16xf16>, %b: vector<16x16xf16>, %c: vector<8x16xf32>, %dst: memref<256x256xf32>) {
    %0 = xegpu.dpas %a, %b, %c <{layout_a = #xegpu.layout<inst_data = [8, 16]>,
                                 layout_b = #xegpu.layout<inst_data = [16, 16]>,
                                 layout_cd = #xegpu.layout<inst_data = [8, 16]>}>
        : vector<8x16xf16>, vector<16x16xf16>, vector<8x16xf32> -> vector<8x16xf32>
    %1 = xegpu.create_nd_tdesc %dst : memref<256x256xf32> -> !xegpu.tensor_desc<8x16xf32>
    xegpu.store_nd %0, %1[0, 0] : vector<8x16xf32>, !xegpu.tensor_desc<8x16xf32>
    gpu.return
  }
}
```

Command:
```console
$ mlir-opt dpas.mlir --xegpu-sg-to-lane-distribute
```

The three layouts are those of `@complete_dpas_inst_data` in `mlir/test/Dialect/XeGPU/propagate-layout-inst-data.mlir`.

## Expected behaviour

The conversion fails with an error. For an `xegpu.load_nd` whose layout has only `inst_data` the same pass says `failed to legalize operation 'xegpu.load_nd' that was explicitly marked illegal`.

## Actual behaviour

```
<unknown>:0: error: expected layout rank to match tensor rank
StorageUniquerSupport.h:180: [...] Assertion `succeeded( ConcreteT::verifyInvariants(getDefaultDiagnosticEmitFn(ctx), args...))' failed.
...
#12 mlir::xegpu::TensorDescType::get(llvm::ArrayRef<long>, mlir::Type, int, bool, mlir::xegpu::MemorySpace, mlir::Attribute) XeGPUDialect.cpp:1796:1
#13 mlir::xegpu::getDistributedVectorType(mlir::VectorType, mlir::xegpu::LayoutAttr) XeGPUUtils.cpp:106:10
#14 (anonymous namespace)::SgToLaneDpas::matchAndRewrite(mlir::xegpu::DpasOp, mlir::xegpu::DpasOpAdaptor, mlir::ConversionPatternRewriter&) const XeGPUSgToLaneDistribute.cpp:247:9
```

An `xegpu.dpas_mx` whose layouts have only `inst_data` gives the same assertion. With `lane_layout` and `lane_data` in the three layouts, the pass succeeds. It also succeeds on this input after `xevm-attach-target` and `xegpu-propagate-layout`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `SgToLaneDpas`, `getDistributedVectorType xegpu`, `xegpu-sg-to-lane-distribute crash`, `xegpu-sg-to-lane-distribute inst_data`, `xegpu TensorDescType layout rank assertion` on 2026-12-28; no report of this bug found.
- #254413 (open) is about casts of the optional accumulator and of optional layouts in the same patterns. A check for missing layouts does not help here, because the layouts are present.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observations:**

`getDistributedVectorType` takes `lane_layout` and `lane_data` from the layout. Both are empty here. It builds a layout of rank 0 from them and a two-dimensional `TensorDescType` with that layout, which asserts:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/Utils/XeGPUUtils.cpp#L90-L106

The function returns a `FailureOr`, and the caller has a message for the failure ("failed to calculate supported lane vector types for DpasOp from layouts"):

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/Transforms/XeGPUSgToLaneDistribute.cpp#L246-L258

**Possible fix direction (not tried):**

Return failure from the helper when `lane_layout` or `lane_data` is empty.

</details>
