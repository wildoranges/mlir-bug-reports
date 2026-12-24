> **Draft note (delete before filing).** F135 and F208, high priority (combined into one issue). Not filed. Per [#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15) of the campaign thread, a batch of high-priority bugs is signed off in the thread before it is filed.

# [fuzzer-found][mlir][XeGPU] convert-vector-to-xegpu and xegpu.create_nd_tdesc mishandle shared/workgroup memory (invalid IR on promoted memref.alloca in gpu-lower-to-xevm-pipeline; silent global descriptors on #gpu.address_space<workgroup>)

## LLVM version and environment

- Commit: `9c9fd7bb3d833bb2d52531da7a324b8a7166ffac` (2026-12-19)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

**Case 1 (address space 3 / promoted `memref.alloca`):** `repro.mlir`, an ordinary `memref.alloca` read with `vector.load` (analogous to upstream `mlir/test/Conversion/VectorToXeGPU/transfer-read-to-xegpu.mlir`, with `vector.load` instead of `vector.transfer_read`):
```mlir
gpu.module @m {
  gpu.func @g(%i: index) -> vector<8xf32> {
    %buf = memref.alloca() : memref<16xf32>
    %0 = vector.load %buf[%i] : memref<16xf32>, vector<8xf32>
    gpu.return %0 : vector<8xf32>
  }
}
```

`repro2.mlir`, a `vector.load` directly from a memref in address space 3:
```mlir
func.func @f(%m: memref<64x16xf32, 3>, %i: index, %j: index) -> vector<4xf32> {
  %0 = vector.load %m[%i, %j] : memref<64x16xf32, 3>, vector<4xf32>
  return %0 : vector<4xf32>
}
```

**Case 2 (`#gpu.address_space<workgroup>`):** `repro_wg.mlir`, a `vector.load` from workgroup (shared) memory:
```mlir
gpu.module @m {
  gpu.func @g(%m: memref<64xf32, #gpu.address_space<workgroup>>, %i: index) -> vector<8xf32> {
    %0 = vector.load %m[%i] : memref<64xf32, #gpu.address_space<workgroup>>, vector<8xf32>
    gpu.return %0 : vector<8xf32>
  }
}
```

`repro_wg_slm.mlir`, the descriptor annotated correctly as shared local memory (`slm`), and `repro_wg_2d.mlir`, a 2-D global descriptor on workgroup memory:
```mlir
gpu.module @m {
  gpu.func @g(%m: memref<64xf32, #gpu.address_space<workgroup>>) {
    %0 = xegpu.create_nd_tdesc %m : memref<64xf32, #gpu.address_space<workgroup>>
        -> !xegpu.tensor_desc<8xf32, #xegpu.block_tdesc_attr<memory_space = slm, boundary_check = false>>
    gpu.return
  }
}
```

```mlir
gpu.module @m {
  gpu.func @g(%m: memref<16x16xf32, #gpu.address_space<workgroup>>) -> vector<8xf32> {
    %t = xegpu.create_nd_tdesc %m : memref<16x16xf32, #gpu.address_space<workgroup>> -> !xegpu.tensor_desc<8x16xf32>
    %v = xegpu.load_nd %t[0, 0] : !xegpu.tensor_desc<8x16xf32> -> vector<8xf32>
    gpu.return %v : vector<8xf32>
  }
}
```

Commands:
```console
$ mlir-opt repro.mlir -o /dev/null && echo verifies
$ mlir-opt repro.mlir --convert-vector-to-xegpu
$ mlir-opt repro.mlir --gpu-lower-to-xevm-pipeline="xegpu-op-level=subgroup enable-vector-to-xegpu=true binary-format=skip"
$ mlir-opt repro2.mlir --convert-vector-to-xegpu
$ mlir-opt repro_wg.mlir --convert-vector-to-xegpu | grep create_nd_tdesc
$ mlir-opt repro_wg_slm.mlir -o /dev/null
$ mlir-opt repro_wg_2d.mlir --convert-xegpu-to-xevm
```

I ran these commands on the commit above. `binary-format=skip` only stops the pipeline before `gpu-module-to-binary`.

## Expected behaviour

`convert-vector-to-xegpu` should either lower `vector.load`/`vector.store` on shared memory (including allocas promoted to SLM by the pass itself and `#gpu.address_space<workgroup>` memrefs) to shared-local-memory accesses, as it already does for `vector.transfer_read`/`transfer_write` (`xegpu.create_mem_desc` + `load_matrix`/`store_matrix`), or leave them unconverted. In addition, `xegpu.create_nd_tdesc` should treat `#gpu.address_space<workgroup>` as shared memory (matching `XeGPUDialect::isSharedMemory` and XeGPU-to-XeVM's `getNumericMemorySpace`), accepting `repro_wg_slm.mlir` and rejecting global descriptors on workgroup memory.

## Actual behaviour

For `repro.mlir`, `--convert-vector-to-xegpu` first moves `%buf = memref.alloca()` to address space 3 (`promoteAllocasToSLM`), then `LoadLowering` lowers `vector.load` to a descriptor in the default (global) memory space, which `CreateNdDescOp::verify` rejects. The upstream pipeline fails identically. For `repro_wg.mlir`, because `CreateNdDescOp::getSourceMemorySpace` misclassifies `#gpu.address_space<workgroup>` as global (`0`), the verifier silently accepts the global descriptor (and rejects the correct `memory_space = slm` annotation in `repro_wg_slm.mlir`), and downstream `--convert-xegpu-to-xevm` fails on `repro_wg_2d.mlir`:

```console
$ mlir-opt repro.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt repro.mlir --convert-vector-to-xegpu
repro.mlir:4:10: error: 'xegpu.create_nd_tdesc' op Memory space mismatch. Source: 3, TensorDesc: 0
    %0 = vector.load %buf[%i] : memref<16xf32>, vector<8xf32>
         ^
repro.mlir:4:10: note: see current operation: %1 = "xegpu.create_nd_tdesc"(%0) <{operandSegmentSizes = array<i32: 1, 0, 0>}> : (memref<16xf32, 3>) -> !xegpu.tensor_desc<8xf32, #xegpu.block_tdesc_attr<boundary_check = false>>
$ mlir-opt repro.mlir '--gpu-lower-to-xevm-pipeline=xegpu-op-level=subgroup enable-vector-to-xegpu=true binary-format=skip'
repro.mlir:4:10: error: 'xegpu.create_nd_tdesc' op Memory space mismatch. Source: 3, TensorDesc: 0
    %0 = vector.load %buf[%i] : memref<16xf32>, vector<8xf32>
         ^
repro.mlir:4:10: note: see current operation: %1 = "xegpu.create_nd_tdesc"(%0) <{operandSegmentSizes = array<i32: 1, 0, 0>}> : (memref<16xf32, 3>) -> !xegpu.tensor_desc<8xf32, #xegpu.block_tdesc_attr<boundary_check = false>>
$ mlir-opt repro2.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt repro2.mlir --convert-vector-to-xegpu
repro2.mlir:2:8: error: 'xegpu.create_nd_tdesc' op Memory space mismatch. Source: 3, TensorDesc: 0
  %0 = vector.load %m[%i, %j] : memref<64x16xf32, 3>, vector<4xf32>
       ^
repro2.mlir:2:8: note: see current operation: %1 = "xegpu.create_nd_tdesc"(%0) <{operandSegmentSizes = array<i32: 1, 0, 0>}> : (memref<16xf32, strided<[1], offset: ?>, 3>) -> !xegpu.tensor_desc<4xf32, #xegpu.block_tdesc_attr<boundary_check = false>>
$ mlir-opt repro_wg.mlir --convert-vector-to-xegpu | grep create_nd_tdesc
      %0 = xegpu.create_nd_tdesc %arg0 : memref<64xf32, #gpu.address_space<workgroup>> -> !xegpu.tensor_desc<8xf32, #xegpu.block_tdesc_attr<boundary_check = false>>
$ mlir-opt repro_wg_slm.mlir -o /dev/null
repro_wg_slm.mlir:3:10: error: 'xegpu.create_nd_tdesc' op Memory space mismatch. Source: 0, TensorDesc: 3
    %0 = xegpu.create_nd_tdesc %m : memref<64xf32, #gpu.address_space<workgroup>>
         ^
repro_wg_slm.mlir:3:10: note: see current operation: %0 = "xegpu.create_nd_tdesc"(%arg0) <{operandSegmentSizes = array<i32: 1, 0, 0>}> : (memref<64xf32, #gpu.address_space<workgroup>>) -> !xegpu.tensor_desc<8xf32, #xegpu.block_tdesc_attr<memory_space = slm, boundary_check = false>>
$ mlir-opt repro_wg_2d.mlir --convert-xegpu-to-xevm
repro_wg_2d.mlir:3:10: error: 'vector.insert' op failed to verify that source operand and result have same element type
    %t = xegpu.create_nd_tdesc %m : memref<16x16xf32, #gpu.address_space<workgroup>> -> !xegpu.tensor_desc<8x16xf32>
         ^
repro_wg_2d.mlir:3:10: note: see current operation: %15 = "vector.insert"(%6, %14) <{static_position = array<i64: 0>}> : (i32, vector<4xi64>) -> vector<4xi64>
```

`vector.store` goes through `StoreLowering`, which has the same hard-coded `xegpu::MemorySpace::Global`. `repro_wg_2d.mlir` also bypasses the verifier restriction that SLM descriptors must be 1-D, because `getSourceMemorySpace()` reports `0` instead of `3`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: Searched open and closed `llvm/llvm-project` issues and PRs for `convert-vector-to-xegpu memory space`, `"Memory space mismatch"`, `promoteAllocasToSLM`, `VectorToXeGPU vector.load`, `getSourceMemorySpace`, and `xegpu workgroup address space` on 2026-12-19; no duplicate found. The alloca promotion was added by PR #197978, whose tests cover `vector.transfer_read` only.

## AI Declaration

This testcase was generated by an automated MLIR testing tool that I am developing; some of its steps use AI. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observations:**

`LoadLowering` and `StoreLowering` always build the descriptor with `xegpu::MemorySpace::Global`:

https://github.com/llvm/llvm-project/blob/9c9fd7bb3d833bb2d52531da7a324b8a7166ffac/mlir/lib/Conversion/VectorToXeGPU/VectorToXeGPU.cpp#L1227-L1258

https://github.com/llvm/llvm-project/blob/9c9fd7bb3d833bb2d52531da7a324b8a7166ffac/mlir/lib/Conversion/VectorToXeGPU/VectorToXeGPU.cpp#L1270-L1303

By contrast, the transfer lowerings in the same file check `XeGPUDialect::isSharedMemory` first and take a separate SLM path:

https://github.com/llvm/llvm-project/blob/9c9fd7bb3d833bb2d52531da7a324b8a7166ffac/mlir/lib/Conversion/VectorToXeGPU/VectorToXeGPU.cpp#L933-L935

The pass starts by moving every non-shared `memref.alloca` to address space 3 (`promoteAllocasToSLM`); its comment explicitly notes that `vector.load` consumers reflect the new memory space:

https://github.com/llvm/llvm-project/blob/9c9fd7bb3d833bb2d52531da7a324b8a7166ffac/mlir/lib/Conversion/VectorToXeGPU/VectorToXeGPU.cpp#L1547-L1559

`CreateNdDescOp::getSourceMemorySpace` recognizes only `IntegerAttr` and `xegpu::MemorySpaceAttr`, defaulting every other memory-space attribute (including `#gpu.address_space<workgroup>`) to `MemorySpace::Global`, which `CreateNdDescOp::verify` then compares against the descriptor's memory space:

https://github.com/llvm/llvm-project/blob/9c9fd7bb3d833bb2d52531da7a324b8a7166ffac/mlir/include/mlir/Dialect/XeGPU/IR/XeGPUOps.td#L198-L212

https://github.com/llvm/llvm-project/blob/9c9fd7bb3d833bb2d52531da7a324b8a7166ffac/mlir/lib/Dialect/XeGPU/IR/XeGPUOps.cpp#L249-L258

Meanwhile, `XeGPUDialect::isSharedMemory` and XeGPU-to-XeVM's `getNumericMemorySpace` both treat `#gpu.address_space<workgroup>` as shared memory:

https://github.com/llvm/llvm-project/blob/9c9fd7bb3d833bb2d52531da7a324b8a7166ffac/mlir/lib/Dialect/XeGPU/IR/XeGPUDialect.cpp#L195-L206

https://github.com/llvm/llvm-project/blob/9c9fd7bb3d833bb2d52531da7a324b8a7166ffac/mlir/lib/Conversion/XeGPUToXeVM/XeGPUToXeVM.cpp#L90-L111

**Possible fix direction (hypothesis):**

In `LoadLowering` and `StoreLowering`, check `XeGPUDialect::isSharedMemory` on the source memref and either lower through the SLM path (`create_mem_desc` + `load_matrix`/`store_matrix`) or return `failure()`. In `CreateNdDescOp::getSourceMemorySpace`, handle `#gpu.address_space<workgroup>` (and `#xevm.addr_space<shared>`) consistently with `XeGPUDialect::isSharedMemory` by returning `MemorySpace::SLM`.

</details>
