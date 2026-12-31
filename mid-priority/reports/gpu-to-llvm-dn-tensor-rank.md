> **Draft note (delete before filing).** Draft, not filed. F538, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `gpu-to-llvm` is a production pass that asserts on valid IR (`gpu.create_dn_tensor` accepts `Variadic<Index>` dims without a rank restriction), while upstream `SparseGPUCodegen` currently only emits 1D and 2D dense tensors.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][gpu] gpu-to-llvm asserts on 0-D or 3-D+ gpu.create_dn_tensor and gpu.destroy_dn_tensor

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`dn-tensor-3d.mlir`:
```mlir
module attributes {gpu.container_module} {
  func.func @dn_tensor_3d(%arg0: index) {
    %token0 = gpu.wait async
    %mem, %token1 = gpu.alloc async [%token0] (%arg0) : memref<?xf64>
    %dn, %token2 = gpu.create_dn_tensor async [%token1] %mem, %arg0, %arg0, %arg0 : index, index, index into memref<?xf64>
    %token3 = gpu.destroy_dn_tensor async [%token2] %dn
    gpu.wait [%token3]
    return
  }
}
```

Command:
```console
$ mlir-opt dn-tensor-3d.mlir --pass-pipeline='builtin.module(gpu-to-llvm)'
```

The same assertion is also hit by a 0-D `gpu.create_dn_tensor`, and independently in `ConvertDestroyDnTensorOpToGpuRuntimeCallPattern` when `gpu.create_dn_tensor` is synchronous (so the create pattern does not match):

`destroy-dn-tensor-3d.mlir`:
```mlir
module attributes {gpu.container_module} {
  func.func @destroy_dn_tensor_3d(%arg0: index) {
    %token0 = gpu.wait async
    %mem, %token1 = gpu.alloc async [%token0] (%arg0) : memref<?xf64>
    %dn = gpu.create_dn_tensor %mem, %arg0, %arg0, %arg0 : index, index, index into memref<?xf64>
    %token2 = gpu.destroy_dn_tensor async [%token1] %dn
    gpu.wait [%token2]
    return
  }
}
```

## Expected behaviour

`gpu.create_dn_tensor` accepts `Variadic<Index>:$dims` with no verifier or documentation restricting it to 1D or 2D. Under `gpu-to-llvm` (which uses partial conversion), unsupported ranks should fail to match cleanly via `notifyMatchFailure` (or be rejected by the op verifier if only 1D and 2D are intended to be valid), rather than crashing with an assertion failure. With 1 or 2 `dims` operands, the pass lowers cleanly to `mgpuCreateDnVec`/`mgpuDestroyDnVec` or `mgpuCreateDnMat`/`mgpuDestroyDnMat`.

## Actual behaviour

On `dn-tensor-3d.mlir`:
```
GPUToLLVMConversion.cpp:1278: virtual LogicalResult (anonymous namespace)::ConvertCreateDnTensorOpToGpuRuntimeCallPattern::matchAndRewrite(gpu::CreateDnTensorOp, OpAdaptor, ConversionPatternRewriter &) const: Assertion `dims.size() == 1 && "Only 1D and 2D tensors are supported"' failed.
```

On `destroy-dn-tensor-3d.mlir`:
```
GPUToLLVMConversion.cpp:1311: virtual LogicalResult (anonymous namespace)::ConvertDestroyDnTensorOpToGpuRuntimeCallPattern::matchAndRewrite(gpu::DestroyDnTensorOp, OpAdaptor, ConversionPatternRewriter &) const: Assertion `dims.size() == 1 && "Only 1D and 2D tensors are supported"' failed.
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ConvertCreateDnTensorOpToGpuRuntimeCallPattern`, `"Only 1D and 2D tensors are supported"`, `gpu.create_dn_tensor gpu-to-llvm`, `create_dn_tensor dims assert`, `CreateDnTensorOp 3D OR 0D OR dims`, `ConvertDestroyDnTensorOpToGpuRuntimeCallPattern` on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`GPU_CreateDnTensorOp` takes `Variadic<Index>:$dims` with no verifier restricting the rank:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/GPU/IR/GPUOps.td#L2308-L2335

Both `ConvertCreateDnTensorOpToGpuRuntimeCallPattern` and `ConvertDestroyDnTensorOpToGpuRuntimeCallPattern` only branch on `dims.size() == 2` and assert `dims.size() == 1` in the `else` branch:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/GPUCommon/GPUToLLVMConversion.cpp#L1258-L1282
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/GPUCommon/GPUToLLVMConversion.cpp#L1299-L1314

Without assertions enabled, `dims.size() == 0` indexes `dims[0]` out of bounds, and `dims.size() >= 3` silently lowers to the 1D runtime calls (`mgpuCreateDnVec` / `mgpuDestroyDnVec`).

**Possible fix direction (not tried):**

Return `rewriter.notifyMatchFailure(op, "only 1D and 2D tensors are supported")` when `dims.size() != 1 && dims.size() != 2` in both patterns (and/or add a verifier to `GPU_CreateDnTensorOp` if the dialect only intends to allow 1D and 2D dense tensors).

</details>
