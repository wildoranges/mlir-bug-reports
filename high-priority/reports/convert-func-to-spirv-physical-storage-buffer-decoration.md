> **Draft note (delete before filing).** Draft, not filed. F550, high priority.
> High: `FuncOpConversion` runs in production passes (`--convert-func-to-spirv`, `--convert-scf-to-spirv`, and IREE's `--iree-convert-to-spirv`), fails on an unmodified upstream test (`@load_store_i32_physical` in `memref-to-spirv.mlir`), and fails directly on the output of upstream `--map-memref-spirv-storage-class` for Vulkan memory space 11.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][SPIR-V] convert-func-to-spirv emits invalid spirv.func missing Aliased/Restrict decoration for PhysicalStorageBuffer memref arguments

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

Reproducer 1 — unmodified upstream test (`@load_store_i32_physical` from `mlir/test/Conversion/MemRefToSPIRV/memref-to-spirv.mlir` with the file's `spirv.target_env`):

`physical-memref.mlir`:
```mlir
module attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.5,
      [
        Shader, Int8, Int16, Int64, Float16, Float64,
        StorageBuffer16BitAccess, StorageUniform16, StoragePushConstant16,
        StorageBuffer8BitAccess, UniformAndStorageBuffer8BitAccess, StoragePushConstant8,
        PhysicalStorageBufferAddresses
      ],
      [SPV_KHR_16bit_storage, SPV_KHR_8bit_storage, SPV_KHR_storage_buffer_storage_class, SPV_KHR_physical_storage_buffer]>,
      #spirv.resource_limits<>>
} {
func.func @load_store_i32_physical(%arg0: memref<i32, #spirv.storage_class<PhysicalStorageBuffer>>) {
  %0 = memref.load %arg0[] : memref<i32, #spirv.storage_class<PhysicalStorageBuffer>>
  memref.store %0, %arg0[] : memref<i32, #spirv.storage_class<PhysicalStorageBuffer>>
  return
}
}
```

Commands:
```console
$ mlir-opt physical-memref.mlir --pass-pipeline='builtin.module(convert-func-to-spirv)'
$ mlir-opt physical-memref.mlir --pass-pipeline='builtin.module(convert-scf-to-spirv)'
```

Reproducer 2 — starting from a plain numeric Vulkan memory space (`11 -> PhysicalStorageBuffer`) via `--map-memref-spirv-storage-class`:

`map-storage-class.mlir`:
```mlir
module attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.6, [Shader, PhysicalStorageBufferAddresses], [SPV_KHR_physical_storage_buffer]>,
    #spirv.resource_limits<>>
} {
func.func @load_store_space11(%arg0: memref<4xf32, 11>) {
  %c0 = arith.constant 0 : index
  %0 = memref.load %arg0[%c0] : memref<4xf32, 11>
  memref.store %0, %arg0[%c0] : memref<4xf32, 11>
  return
}
}
```

Command:
```console
$ mlir-opt map-storage-class.mlir --pass-pipeline='builtin.module(map-memref-spirv-storage-class,convert-func-to-spirv)'
```

## Expected behaviour

`FuncOpConversion` (used by `--convert-func-to-spirv`, `--convert-scf-to-spirv`, and downstream pipelines) should either conservatively attach `{spirv.decoration = #spirv.decoration<Aliased>}` (or `AliasedPointer` for nested pointers) to converted `PhysicalStorageBuffer` pointer parameters that lack an `Aliased`/`Restrict` decoration, or reject the conversion cleanly via `notifyMatchFailure`, rather than emitting a verifier-invalid `spirv.func`.

## Actual behaviour

For both `physical-memref.mlir` (with `--convert-func-to-spirv` or `--convert-scf-to-spirv`) and `map-storage-class.mlir` (with `map-memref-spirv-storage-class` followed by `convert-func-to-spirv` or `convert-scf-to-spirv`):
```
error: 'spirv.func' op with physical buffer pointer must be decorated either 'Aliased' or 'Restrict'
```

With `--verify-each=false`, `--convert-func-to-spirv` exits 0 and emits the undecorated invalid `spirv.func`. Adding `{spirv.decoration = #spirv.decoration<Aliased>}` to `%arg0` makes both passes succeed (exit 0).

The same omission also affects `--convert-gpu-to-spirv` (`lowerAsEntryFunction` in `GPUToSPIRV.cpp`) when a `gpu.func` takes an undecorated `PhysicalStorageBuffer` memref parameter, and IREE's `iree-convert-to-spirv` (checked with `iree-opt` of IREE `d7527a5cff72`) hits the same error on a `func.func` with an undecorated `PhysicalStorageBuffer` memref argument while succeeding when `Aliased` is present.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the high-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/high-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `"with physical buffer pointer must be decorated either"`, `"FuncOpConversion" "PhysicalStorageBuffer"`, `"convert-func-to-spirv" "PhysicalStorageBuffer" OR "Aliased"`, `"spirv.func" "PhysicalStorageBuffer" "Aliased" OR "Restrict"`, and `"map-memref-storage-class" "PhysicalStorageBuffer"` on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`FuncOpConversion::matchAndRewrite` converts each `func.func` argument type via the `SPIRVTypeConverter` (turning `memref<..., #spirv.storage_class<PhysicalStorageBuffer>>` into `!spirv.ptr<..., PhysicalStorageBuffer>`) and copies `funcOp.getArgAttrsAttr()` verbatim without checking or adding `Aliased`/`Restrict`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/Transforms/SPIRVConversion.cpp#L1008-L1055

`spirv::FuncOp::verify()` enforces the `SPV_KHR_physical_storage_buffer` requirement that any `PhysicalStorageBuffer` pointer parameter be decorated with either `Aliased` or `Restrict` (or `AliasedPointer`/`RestrictPointer` for a pointer to a physical storage buffer pointer):

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/IR/SPIRVOps.cpp#L1303-L1324

Meanwhile, `--map-memref-spirv-storage-class` maps numeric Vulkan memory space `11` directly to `#spirv.storage_class<PhysicalStorageBuffer>` on function signatures without attaching argument decorations:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/MemRefToSPIRV/MapMemRefStorageClassPass.cpp#L49-L61

`lowerAsEntryFunction` in `GPUToSPIRV.cpp` copies `funcOp.getArgAttrsAttr()` in the same way:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/GPUToSPIRV/GPUToSPIRV.cpp#L294-L298

**Possible fix direction (not tried):**

In `FuncOpConversion::matchAndRewrite` (and `lowerAsEntryFunction` in `GPUToSPIRV.cpp`), inspect the converted argument types; if a parameter is a `PhysicalStorageBuffer` pointer (or points to one) and lacks `Aliased`/`Restrict` (or `AliasedPointer`/`RestrictPointer`), either conservatively attach `spirv.decoration = #spirv.decoration<Aliased>` (or `AliasedPointer`) or return `rewriter.notifyMatchFailure(...)`.

</details>
