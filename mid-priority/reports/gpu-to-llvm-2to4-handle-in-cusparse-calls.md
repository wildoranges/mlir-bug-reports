> **Draft note (delete before filing).** F361, mid priority. Not filed. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `gpu-to-llvm` is a production pass and the wrong call is visible in its output, but nothing was found that writes such a program. In MLIR's sources only `sparse-gpu-codegen` writes these ops, and it uses 2:4 matrices for SpMM only.
> Against it: SDDMM, SpMV and SpGEMM with a 2:4 matrix are not supported at all, so what is missing is a refusal. Nothing was run on a GPU; what the runtime does with the handle was read from its source.

# [fuzzer-found][mlir][gpu] gpu-to-llvm passes a cuSPARSELt 2:4 matrix handle to cuSPARSE calls (gpu.sddmm, gpu.spmv, SpGEMM)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`sddmm.mlir`:
```mlir
module attributes {gpu.container_module} {
  func.func @sddmm(%arg0: index, %mem1: memref<?xf16>, %mem2: memref<?xf16>) {
    %token0 = gpu.wait async
    %spmat, %token4 = gpu.create_2to4_spmat async [%token0] {PRUNE_AND_CHECK} %arg0, %arg0, %mem1 : memref<?xf16>
    %dnmat, %token5 = gpu.create_dn_tensor async [%token4] %mem2, %arg0, %arg0 : index, index into memref<?xf16>
    %bufferSz, %token6 = gpu.sddmm_buffer_size async [%token5] %dnmat, %dnmat, %spmat into f16
    %buf, %token = gpu.alloc async [%token6] (%bufferSz) : memref<?xi8>
    %token7 = gpu.sddmm async [%token]  %dnmat, %dnmat, %spmat, %buf : memref<?xi8> into f16
    %token8 = gpu.destroy_sp_mat async [%token7] %spmat
    %token9 = gpu.destroy_dn_tensor async [%token8] %dnmat
    gpu.wait [%token9]
    return
  }
}
```

Command (`--canonicalize` only makes the handle easier to follow):
```console
$ mlir-opt sddmm.mlir --gpu-to-llvm --canonicalize
```

It follows `@sddmm` of `mlir/test/Conversion/GPUCommon/lower-sparse-to-gpu-runtime-calls.mlir`, with `gpu.create_2to4_spmat` in place of `gpu.create_csr`, `f16` elements, and the buffers as function arguments. The caller is assumed to have created both sparse environments and copied the buffers to the device. I ran the command on the commit above.

## Expected behaviour

The op is not converted, or the pass reports that a 2:4 matrix is not supported here. All sparse matrix handles have the same type, and the descriptions of `gpu.sddmm` and `gpu.spmv` do not exclude 2:4 matrices.

## Actual behaviour

The pass succeeds. `%6` is created and destroyed as a cuSPARSELt matrix, but in between it goes to the cuSPARSE functions:

```mlir
    %6 = llvm.alloca %0 x !llvm.array<44104 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    llvm.call @mgpuCusparseLtCreate2To4SpMat(%6, %arg0, %arg0, %arg1, %4, %5) : (!llvm.ptr, i64, i64, !llvm.ptr, i32, !llvm.ptr) -> ()
    %7 = llvm.call @mgpuCreateDnMat(%arg0, %arg0, %arg6, %4, %5) : (i64, i64, !llvm.ptr, i32, !llvm.ptr) -> !llvm.ptr
    %8 = llvm.call @mgpuSDDMMBufferSize(%3, %3, %7, %7, %6, %4, %5) : (i32, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr) -> i64
```
```mlir
    llvm.call @mgpuSDDMM(%3, %3, %7, %7, %6, %4, %11, %5) : (i32, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> ()
    llvm.call @mgpuDestroyCuSparseLtSpMat(%6, %5) : (!llvm.ptr, !llvm.ptr) -> ()
```

`gpu.spmv` with a 2:4 matrix is converted to `mgpuSpMV` in the same way. With a 2:4 matrix as the second operand of `gpu.spgemm_work_estimation_or_compute` and `gpu.spgemm_copy`, its handle goes to `mgpuSpGEMMWorkEstimation`, `mgpuSpGEMMCompute` and `mgpuSpGEMMCopy`. I did not run the program on a GPU.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `gpu.sddmm 2:4`, `gpu.create_2to4_spmat`, `gpu-to-llvm 2to4`, `is2To4Sparsity`, `gpu.spgemm 2:4`, `gpu.spgemm_work_estimation_or_compute` on 2026-12-25; no report of this bug found.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The pattern for `gpu.sddmm` does not ask what kind of matrix it has:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/GPUCommon/GPUToLLVMConversion.cpp#L1617-L1637

The patterns for `gpu.spmm`, `gpu.spmm_buffer_size` and `gpu.destroy_sp_mat` do, with `is2To4Sparsity`:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/GPUCommon/GPUToLLVMConversion.cpp#L1587-L1599

In the CUDA wrappers, the handle of a 2:4 matrix points to a `cusparseLtSpMatHandleAndData`, and `mgpuSDDMMBufferSize` and `mgpuSDDMM` cast it to a `cusparseSpMatDescr_t`:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/ExecutionEngine/CudaRuntimeWrappers.cpp#L931-L940

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/ExecutionEngine/CudaRuntimeWrappers.cpp#L809-L842

**Possible fix direction:**

Fail to match in these patterns when `is2To4Sparsity` is true, or reject such handles in the verifiers. `is2To4Sparsity` needs the op that defines the handle, so it cannot be called as it is when the handle is a function argument. I have not tried it.

</details>
