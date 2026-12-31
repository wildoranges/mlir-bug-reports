> Draft, not filed. F438.
> Mid: the crash is in ordinary conversion passes, on valid IR with ordinary types. `--map-memref-spirv-storage-class` writes the `Image` class for memory space 12, but I wrote the 12 by hand and found no frontend that selects it for these element types. That decides the tier.

# [fuzzer-found][mlir][spirv] SPIRVTypeConverter hits llvm_unreachable for memrefs in the Image storage class with i8, i1, i64 or f64 elements

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`image-i8.mlir`:
```mlir
module attributes {
  spirv.target_env = #spirv.target_env<#spirv.vce<v1.0, [
    Shader,
    PhysicalStorageBufferAddresses,
    Image1D,
    StorageImageExtendedFormats,
    Float16,
    StorageBuffer16BitAccess,
    StorageUniform16,
    Int16
  ], [
    SPV_KHR_storage_buffer_storage_class,
    SPV_KHR_physical_storage_buffer,
    SPV_KHR_16bit_storage
  ]>, #spirv.resource_limits<>>
} {
  func.func @load_from_image_2D_i8(%arg0: memref<2x3xi8, #spirv.storage_class<Image>>) -> i8 {
    %x = arith.constant 2 : index
    %y = arith.constant 1 : index
    %0 = memref.load %arg0[%y, %x] : memref<2x3xi8, #spirv.storage_class<Image>>
    return %0 : i8
  }
}
```

Command:
```console
$ mlir-opt image-i8.mlir --convert-memref-to-spirv
```

This is `@load_from_image_2D_i32` of `mlir/test/Conversion/MemRefToSPIRV/memref-to-spirv.mlir`. I changed the element type from `i32` to `i8` and return the loaded value instead of storing it.

`i1`, `i64` and `f64` in place of `i8` crash as well. So does the same function with the numeric memory space `12` in place of `#spirv.storage_class<Image>`, if `--map-memref-spirv-storage-class` runs first: it turns the `12` into `Image`.

## Expected behaviour

No crash. For the other images that are not supported, the pass leaves the `memref.load` as it is, and tests in the same file check that no `spirv.Image` or `spirv.ImageFetch` is created: rank 0 (`@load_from_image_2D_rank0`), rank 4 (`@load_from_image_2D_rank4`), vector elements (`@load_from_image_2D_vector`) and a layout that is not a permutation (`@load_non_perm_layout`).

## Actual behaviour

(The build directory is removed from the path.)

```
Unhandled integer type!
UNREACHABLE executed at mlir/lib/Dialect/SPIRV/Transforms/SPIRVConversion.cpp:662!
```

For `f64` the message is `Unhandled element type!`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `"Unhandled integer type!"`, `"getImageFormat"`, `"ImageLoadOpPattern"`, `spirv image memref i1 crash`, `convert-memref-to-spirv image storage class unreachable` and `getImageFormat i8 image` on 2026-12-28; no report of this bug found.
- PR #150978 added the image lowering. It names fp32, fp16 and signed and unsigned 32-bit and 16-bit integers as the supported types.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`convertMemrefType` returns a null type when the element type of an image is not a `spirv::ScalarType`. It does the same for microscaling types. `i1`, `i8`, `i64` and `f64` are SPIR-V scalar types and no microscaling types, so they pass both checks:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/Transforms/SPIRVConversion.cpp#L696-L713

`getImageFormat` then has cases for `f16`, `f32` and integers of 16 and 32 bits only, and treats every other type as unreachable:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/Transforms/SPIRVConversion.cpp#L647-L667

`--convert-func-to-spirv` and `--convert-scf-to-spirv` use the same type converter. They crash on this input too.

**Possible fix direction (not tried):**

Let `getImageFormat` return `std::nullopt` for the types that it does not know, and return a null type from `convertMemrefType` in that case, as for the other images that it does not support.

</details>
