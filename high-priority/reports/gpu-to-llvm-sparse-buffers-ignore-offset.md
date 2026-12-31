> **Draft, not filed.** F360, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High because of condition 3 alone: `gpu-to-llvm` is a production pass (the sparsifier and the NVVM, ROCDL and XeVM pipelines run it), and the wrong pointer is visible in its output and was shown by execution.
> Against it: no producer was found. In MLIR's sources only `sparse-gpu-codegen` writes these ops, and the buffers that I traced there are whole device allocations. If that weighs more, this belongs on the mid-priority list. Nothing was run on a GPU; the execution used a stand-in for the runtime library on the CPU.

# [fuzzer-found][mlir][gpu] gpu-to-llvm passes the allocated pointer of a memref to the sparse runtime calls and drops its offset and stride (wrong matrix)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`coo.mlir`, a sparse matrix whose row and column indices are in one device buffer, the rows first and the columns after them:
```mlir
module attributes {gpu.container_module} {
  func.func @matvec(%arg0: index, %idx: memref<?xindex>, %mem2: memref<?xf64>) {
    %cols = memref.reinterpret_cast %idx to offset: [%arg0], sizes: [%arg0], strides: [1] : memref<?xindex> to memref<?xindex, strided<[1], offset: ?>>
    %token0 = gpu.wait async
    %spmat, %token4 = gpu.create_coo async [%token0] %arg0, %arg0, %arg0, %idx, %cols, %mem2 : memref<?xindex>, memref<?xindex, strided<[1], offset: ?>>, memref<?xf64>
    %token8 = gpu.destroy_sp_mat async [%token4] %spmat
    gpu.wait [%token8]
    return
  }
}
```

Command (`--canonicalize` only makes the pointers readable):
```console
$ mlir-opt coo.mlir --gpu-to-llvm --canonicalize
```

It follows `@matvec` of `mlir/test/Conversion/GPUCommon/lower-sparse-to-gpu-runtime-calls.mlir`. The buffers are function arguments that the caller has already copied to the device, the column indices are a view, and the multiplication is left out.

The same happens with `memref.view`, whose result has the identity layout. `view.mlir`:
```mlir
module attributes {gpu.container_module} {
  func.func @matmul(%arg0: index, %n1: index, %pool: memref<?xi8>, %b0: index, %b1: index, %b2: index) {
    %pos = memref.view %pool[%b0][%n1] : memref<?xi8> to memref<?xindex>
    %cols = memref.view %pool[%b1][%arg0] : memref<?xi8> to memref<?xindex>
    %mem2 = memref.view %pool[%b2][%arg0] : memref<?xi8> to memref<?xf64>
    %token0 = gpu.wait async
    %spmat, %token4 = gpu.create_csr async [%token0] %arg0, %arg0, %arg0, %pos, %cols, %mem2 : memref<?xindex>, memref<?xindex>, memref<?xf64>
    %token8 = gpu.destroy_sp_mat async [%token4] %spmat
    gpu.wait [%token8]
    return
  }
}
```

```console
$ mlir-opt view.mlir --gpu-to-llvm --canonicalize
```

I ran the commands on the commit above.

## Expected behaviour

The runtime gets the address of the first element of each view: the aligned pointer plus the offset. A layout that the runtime call cannot express, such as a stride of 2, is refused.

## Actual behaviour

The pointers to the row and the column indices are the same (`%arg1`). The CUDA wrapper hands both to `cusparseCreateCoo` as they are, so whatever uses the matrix sees the row indices in both places:

```mlir
    %3 = llvm.call @mgpuCreateCoo(%arg0, %arg0, %arg0, %arg1, %arg1, %arg6, %1, %0, %2) : (i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, i32, !llvm.ptr) -> !llvm.ptr
```

For `view.mlir`, positions, indices and values all get the start of the pool:

```mlir
    %3 = llvm.call @mgpuCreateCsr(%arg0, %arg0, %arg0, %arg2, %arg2, %arg2, %1, %1, %0, %2) : (i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, i32, i32, !llvm.ptr) -> !llvm.ptr
```

I also ran a complete program on the CPU. It defines the `mgpu` functions itself, and its `mgpuCreateCoo` prints the first two row indices and the first two column indices that it reads. The matrix is 4x4 with entries at (0, 2) and (1, 3). `@two_buffers` builds it from separate buffers, `@one_buffer` from one:

<details>
<summary>cpu.mlir</summary>

```mlir
module attributes {gpu.container_module} {
  // A runtime on the CPU in place of CUDA: device memory is malloc, and mgpuCreateCoo prints the first two elements that it reads from each index pointer.
  llvm.func @malloc(i64) -> !llvm.ptr
  llvm.func @printI64(i64)
  llvm.func @printComma()
  llvm.func @printNewline()
  llvm.func @mgpuStreamCreate() -> !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.func @mgpuStreamSynchronize(%s: !llvm.ptr) { llvm.return }
  llvm.func @mgpuStreamDestroy(%s: !llvm.ptr) { llvm.return }
  llvm.func @mgpuMemAlloc(%size: i64, %s: !llvm.ptr, %shared: i8) -> !llvm.ptr {
    %0 = llvm.call @malloc(%size) : (i64) -> !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.func @mgpuMemcpy(%dst: !llvm.ptr, %src: !llvm.ptr, %size: i64, %s: !llvm.ptr) {
    "llvm.intr.memcpy"(%dst, %src, %size) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.return
  }
  llvm.func @print2(%p: !llvm.ptr) {
    %q = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %a = llvm.load %p : !llvm.ptr -> i64
    %b = llvm.load %q : !llvm.ptr -> i64
    llvm.call @printI64(%a) : (i64) -> ()
    llvm.call @printComma() : () -> ()
    llvm.call @printI64(%b) : (i64) -> ()
    llvm.call @printNewline() : () -> ()
    llvm.return
  }
  llvm.func @mgpuCreateCoo(%rows: i64, %cols: i64, %nnz: i64, %rowIdxs: !llvm.ptr, %colIdxs: !llvm.ptr, %values: !llvm.ptr, %itp: i32, %dtp: i32, %s: !llvm.ptr) -> !llvm.ptr {
    llvm.call @print2(%rowIdxs) : (!llvm.ptr) -> ()
    llvm.call @print2(%colIdxs) : (!llvm.ptr) -> ()
    llvm.return %rowIdxs : !llvm.ptr
  }
  llvm.func @mgpuDestroySpMat(%m: !llvm.ptr, %s: !llvm.ptr) { llvm.return }

  // Rows and columns are one device buffer: rows first, then columns.
  func.func @one_buffer(%n: index, %nnz: index, %h_idx: memref<?xindex>, %h_val: memref<?xf64>) {
    %c2 = arith.constant 2 : index
    %nnz2 = arith.muli %nnz, %c2 : index
    %t0 = gpu.wait async
    %idx, %t1 = gpu.alloc async [%t0] (%nnz2) : memref<?xindex>
    %val, %t2 = gpu.alloc async [%t1] (%nnz) : memref<?xf64>
    %t3 = gpu.memcpy async [%t2] %idx, %h_idx : memref<?xindex>, memref<?xindex>
    %t4 = gpu.memcpy async [%t3] %val, %h_val : memref<?xf64>, memref<?xf64>
    %rows = memref.subview %idx[0] [%nnz] [1] : memref<?xindex> to memref<?xindex>
    %cols = memref.subview %idx[%nnz] [%nnz] [1] : memref<?xindex> to memref<?xindex, strided<[1], offset: ?>>
    %spmat, %t5 = gpu.create_coo async [%t4] %n, %n, %nnz, %rows, %cols, %val : memref<?xindex>, memref<?xindex, strided<[1], offset: ?>>, memref<?xf64>
    %t6 = gpu.destroy_sp_mat async [%t5] %spmat
    gpu.wait [%t6]
    return
  }
  // The same matrix from two device buffers.
  func.func @two_buffers(%n: index, %nnz: index, %h_rows: memref<?xindex>, %h_cols: memref<?xindex>, %h_val: memref<?xf64>) {
    %t0 = gpu.wait async
    %rows, %t1 = gpu.alloc async [%t0] (%nnz) : memref<?xindex>
    %cols, %t2 = gpu.alloc async [%t1] (%nnz) : memref<?xindex>
    %val, %t3 = gpu.alloc async [%t2] (%nnz) : memref<?xf64>
    %t4 = gpu.memcpy async [%t3] %rows, %h_rows : memref<?xindex>, memref<?xindex>
    %t5 = gpu.memcpy async [%t4] %cols, %h_cols : memref<?xindex>, memref<?xindex>
    %t6 = gpu.memcpy async [%t5] %val, %h_val : memref<?xf64>, memref<?xf64>
    %spmat, %t7 = gpu.create_coo async [%t6] %n, %n, %nnz, %rows, %cols, %val : memref<?xindex>, memref<?xindex>, memref<?xf64>
    %t8 = gpu.destroy_sp_mat async [%t7] %spmat
    gpu.wait [%t8]
    return
  }
  memref.global constant @g_idx : memref<4xindex> = dense<[0, 1, 2, 3]>
  memref.global constant @g_rows : memref<2xindex> = dense<[0, 1]>
  memref.global constant @g_cols : memref<2xindex> = dense<[2, 3]>
  memref.global constant @g_val : memref<2xf64> = dense<[1.0, 1.0]>
  // A 4x4 matrix with entries at (0, 2) and (1, 3).
  func.func @main() {
    %c4 = arith.constant 4 : index
    %c2 = arith.constant 2 : index
    %0 = memref.get_global @g_idx : memref<4xindex>
    %1 = memref.get_global @g_rows : memref<2xindex>
    %2 = memref.get_global @g_cols : memref<2xindex>
    %3 = memref.get_global @g_val : memref<2xf64>
    %idx = memref.cast %0 : memref<4xindex> to memref<?xindex>
    %rows = memref.cast %1 : memref<2xindex> to memref<?xindex>
    %cols = memref.cast %2 : memref<2xindex> to memref<?xindex>
    %val = memref.cast %3 : memref<2xf64> to memref<?xf64>
    call @two_buffers(%c4, %c2, %rows, %cols, %val) : (index, index, memref<?xindex>, memref<?xindex>, memref<?xf64>) -> ()
    call @one_buffer(%c4, %c2, %idx, %val) : (index, index, memref<?xindex>, memref<?xf64>) -> ()
    return
  }
}
```

</details>

```console
$ mlir-opt cpu.mlir --expand-strided-metadata --gpu-to-llvm --reconcile-unrealized-casts | mlir-runner -e main -entry-point-result=void -shared-libs=$LLVM_BUILD/lib/libmlir_c_runner_utils.so
0, 1
2, 3
0, 1
0, 1
```

The last line should be `2, 3`. As it is, the indices describe entries at (0, 0) and (1, 1).

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `gpu.create_coo strided`, `gpu.create_coo gpu-to-llvm`, `gpu.create_csr strided memref`, `ConvertCreateCooOpToGpuRuntimeCallPattern`, `gpu.set_csr_pointers`, `ConvertSetCsrPointersOpToGpuRuntimeCallPattern`, `gpu sparse memref offset ignored` on 2026-12-25; no report of this bug found.
- Similar, for other ops: PR #85652 (merged) added strided memrefs to the TMA descriptors, and PR #170541 (merged) added the offset of a subview in the XeGPU to XeVM conversion.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The pattern for `gpu.create_coo` takes the allocated pointer of the descriptor, which is only meant for deallocation, and does not check the layout:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/GPUCommon/GPUToLLVMConversion.cpp#L1326-L1332

The pattern for `gpu.set_csr_pointers` does the same:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/GPUCommon/GPUToLLVMConversion.cpp#L1769-L1774

I also ran `gpu.create_dn_tensor`, `gpu.create_coo_aos`, `gpu.create_csr`, `gpu.create_csc`, `gpu.create_bsr`, `gpu.create_2to4_spmat` and the buffers of `gpu.spmv`, `gpu.spmm`, `gpu.sddmm` and `gpu.spgemm_work_estimation_or_compute` with a view that has an offset. None of them adds it.

The pattern for `gpu.memcpy` checks the layout of its source and uses the aligned pointers:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/GPUCommon/GPUToLLVMConversion.cpp#L1141-L1144

A check of the layout alone is not enough: `memref.view` puts its shift into the aligned pointer.

**Possible fix direction:**

Use `MemRefDescriptor::bufferPtr`, which adds the offset to the aligned pointer, and fail to match for a layout that the wrapper cannot express: a stride other than 1 in a buffer of one dimension, or gaps between the rows of a dense matrix (`mgpuCreateDnMat` takes the number of columns as the leading dimension). I have not tried it.

</details>
