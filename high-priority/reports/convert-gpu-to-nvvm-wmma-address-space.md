> **Draft note (delete before filing).** Draft, not filed. F540, high priority.
> High: `convert-gpu-to-nvvm` (and IREE's `iree-convert-to-nvvm`) produces invalid `nvvm.wmma.load` / `nvvm.wmma.store` on valid IR, and existing production passes (`convert-vector-to-gpu`, IREE's `iree-llvmgpu-vector-to-gpu`) produce `gpu.subgroup_mma_load_matrix` on `#gpu.address_space<constant>` from standard `vector.transfer_read` + `vector.contract` IR (the same address space IREE's bufferizer assigns to CUDA constants).
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][gpu] convert-gpu-to-nvvm emits invalid nvvm.wmma.load and nvvm.wmma.store for unsupported memory spaces

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

Direct `convert-gpu-to-nvvm` reproducer (`load-constant-space.mlir`):
```mlir
gpu.module @test_module {
  func.func @wmma_load_constant(%src: memref<32x32xf16, #gpu.address_space<constant>>) -> !gpu.mma_matrix<16x16xf16, "AOp"> {
    %c0 = arith.constant 0 : index
    %0 = gpu.subgroup_mma_load_matrix %src[%c0, %c0] leadDimension 32 : memref<32x32xf16, #gpu.address_space<constant>> -> !gpu.mma_matrix<16x16xf16, "AOp">
    return %0 : !gpu.mma_matrix<16x16xf16, "AOp">
  }
}
```

Command:
```console
$ mlir-opt load-constant-space.mlir --pass-pipeline='builtin.module(gpu.module(convert-gpu-to-nvvm))'
```

The same bug affects `gpu.subgroup_mma_store_matrix` (`store-local-space.mlir`):
```mlir
gpu.module @test_module {
  func.func @wmma_store_local(%mat: !gpu.mma_matrix<16x16xf16, "COp">, %dst: memref<32x32xf16, 5>) {
    %c0 = arith.constant 0 : index
    gpu.subgroup_mma_store_matrix %mat, %dst[%c0, %c0] leadDimension 32 : !gpu.mma_matrix<16x16xf16, "COp">, memref<32x32xf16, 5>
    return
  }
}
```

It is also reached from standard vector IR via `convert-vector-to-gpu` (`vector-to-gpu-constant.mlir`, adapted from `mlir/test/Conversion/VectorToGPU/vector-to-mma-ops.mlir` by placing operand A in `#gpu.address_space<constant>`):
```mlir
#map0 = affine_map<(d0, d1) -> (d1, d0)>
#map1 = affine_map<(d0, d1, d2) -> (d0, d2)>
#map2 = affine_map<(d0, d1, d2) -> (d1, d2)>
#map3 = affine_map<(d0, d1, d2) -> (d0, d1)>

gpu.module @test_module {
  func.func @matmul_constant_a(%arg0: memref<16x16xf16, #gpu.address_space<constant>>, %arg1: memref<16x16xf16, #gpu.address_space<workgroup>>, %arg2: memref<16x16xf16, #gpu.address_space<global>>) {
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.000000e+00 : f16
    %A = vector.transfer_read %arg0[%c0, %c0], %cst {in_bounds = [true, true]} : memref<16x16xf16, #gpu.address_space<constant>>, vector<16x16xf16>
    %B = vector.transfer_read %arg1[%c0, %c0], %cst {permutation_map = #map0, in_bounds = [true, true]} : memref<16x16xf16, #gpu.address_space<workgroup>>, vector<16x16xf16>
    %C = vector.transfer_read %arg2[%c0, %c0], %cst {in_bounds = [true, true]} : memref<16x16xf16, #gpu.address_space<global>>, vector<16x16xf16>
    %D = vector.contract {indexing_maps = [#map1, #map2, #map3], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %A, %B, %C : vector<16x16xf16>, vector<16x16xf16> into vector<16x16xf16>
    vector.transfer_write %D, %arg2[%c0, %c0] {in_bounds = [true, true]} : vector<16x16xf16>, memref<16x16xf16, #gpu.address_space<global>>
    return
  }
}
```

Command:
```console
$ mlir-opt vector-to-gpu-constant.mlir --pass-pipeline='builtin.module(gpu.module(func.func(convert-vector-to-gpu,canonicalize),convert-gpu-to-nvvm))'
```

## Expected behaviour

`WmmaLoadOpToNVVMLowering` and `WmmaStoreOpToNVVMLowering` should reject pointers outside the memory spaces allowed by `nvvm.wmma.load` / `nvvm.wmma.store` (0 generic, 1 global, 3 shared) via `notifyMatchFailure` rather than emitting unverifiable NVVM IR. In addition, `convert-vector-to-gpu` should not rewrite `vector.transfer_read` / `vector.transfer_write` on unsupported memory spaces (such as `#gpu.address_space<constant>`) into `gpu.subgroup_mma_{load,store}_matrix` if those ops are only intended for global/shared memory. Changing `#gpu.address_space<constant>` to `#gpu.address_space<global>` (or space `5` to `3`) succeeds cleanly in all cases.

## Actual behaviour

On `load-constant-space.mlir` (and `vector-to-gpu-constant.mlir`):
```
error: 'nvvm.wmma.load' op expected source pointer in memory space 0, 1, 3
```

On `store-local-space.mlir`:
```
error: 'nvvm.wmma.store' op expected operands to be a source pointer in memory space 0, 1, 3
```

With `--verify-each=false`, `convert-gpu-to-nvvm` exits 0 and emits `"nvvm.wmma.load"` with `!llvm.ptr<4>` and `"nvvm.wmma.store"` with `!llvm.ptr<5>`.

In IREE (`d7527a5cff72`, `iree-opt` with `--iree-gpu-test-target=sm_80`), running `iree-llvmgpu-vector-to-gpu,canonicalize,iree-convert-to-nvvm` on a `hal.executable` whose matrix A is a `memref.global "private" constant` in `#gpu.address_space<constant>` produces the same `gpu.subgroup_mma_load_matrix` and fails in `iree-convert-to-nvvm` with the same `nvvm.wmma.load` verifier error.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the high-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/high-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `WmmaLoadOpToNVVMLowering OR WmmaStoreOpToNVVMLowering`, `"expected source pointer in memory space"`, `subgroup_mma_load_matrix "memory space"`, `nvvm.wmma.load "memory space"`, `WmmaOpsToNvvm`, `subgroup_mma_store_matrix nvvm` on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`nvgpu::populateCommonGPUTypeAndAttributeConversions` maps `#gpu.address_space<constant>` to `NVVM::NVVMMemorySpace::Constant` (4), while numeric spaces such as `5` (`Local`) are preserved as-is:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/NVGPUToNVVM/NVGPUToNVVM.cpp#L2583-L2597

Both `WmmaLoadOpToNVVMLowering` and `WmmaStoreOpToNVVMLowering` compute `dataPtr` via `getStridedElementPtr` and pass it directly to `NVVM::WMMALoadOp` / `NVVM::WMMAStoreOp` without checking the address space:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/GPUToNVVM/WmmaOpsToNvvm.cpp#L130-L146
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/GPUToNVVM/WmmaOpsToNvvm.cpp#L193-L206

`NVVM::WMMALoadOp::verify` and `NVVM::WMMAStoreOp::verify` only permit address spaces 0, 1, and 3:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/LLVMIR/IR/NVVMMmaOps.cpp#L2162-L2168
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/LLVMIR/IR/NVVMMmaOps.cpp#L2192-L2198

Upstream `convert-vector-to-gpu` also emits `gpu.subgroup_mma_{load,store}_matrix` without checking the memref's memory space:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/VectorToGPU/VectorToGPU.cpp#L142-L185

**Possible fix direction (not tried):**

Check `cast<LLVM::LLVMPointerType>(dataPtr.getType()).getAddressSpace()` against `{0, NVVM::NVVMMemorySpace::Global, NVVM::NVVMMemorySpace::Shared}` in `WmmaLoadOpToNVVMLowering` and `WmmaStoreOpToNVVMLowering`, returning `rewriter.notifyMatchFailure` otherwise (analogous to the `leadDimension` range check). In `VectorToGPU.cpp`, reject `vector.transfer_read`/`vector.transfer_write` on unsupported memory spaces (such as `#gpu.address_space<constant>`) when lowering to `gpu.subgroup_mma_{load,store}_matrix`.

</details>
