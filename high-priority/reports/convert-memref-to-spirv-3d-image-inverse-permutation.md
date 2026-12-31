> **Draft note (delete before filing).** Draft, not filed. F655, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High: `convert-memref-to-spirv` (and `convert-scf-to-spirv`) is a production conversion pass, and it silently emits wrong `spirv.ImageFetch` coordinates for cyclic 3D permutation layouts, plain in its output and confirmed by `--normalize-memrefs`.
> Against it: SPIR-V was not executed (the wrong texel access and out-of-bounds coordinates are deduced from the emitted IR); the input is modified from an upstream test (changing the `#custom` map and making the indices in-bounds); no real program or pass producing such an image layout was searched for; and there is no whole compilation. Found by reading source code, not by an automated fuzzing run.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][SPIR-V] convert-memref-to-spirv applies the inverse layout permutation to 3D image memref.load coordinates (silent wrong coordinates)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

Caveats up front: SPIR-V was not executed; the wrong texel fetch is read directly from the emitted `spirv.ImageFetch` coordinates and confirmed against `--normalize-memrefs`. The reproducer is extracted from an upstream test with two edits (changing `#custom` to a 3-cycle permutation and making the indices in-bounds `[1, 2, 3]`), and no real program or pass producing a 3D image memref with a cyclic layout was checked.

`rotate-120.mlir` is `@load_from_custom_layout_image_3D` from `mlir/test/Conversion/MemRefToSPIRV/memref-to-spirv.mlir`, changing `#custom` from `(d0, d1, d2) -> (d2, d1, d0)` to `(d0, d1, d2) -> (d1, d2, d0)` and ordering the load indices `[%z, %y, %x]` = `[1, 2, 3]` so they are in-bounds for `2x3x4` (as in `@load_from_image_3D` in the same file; the original `[3, 2, 1]` indices produce the same permutation error):

```mlir
#custom = affine_map<(d0, d1, d2) -> (d1, d2, d0)>
module attributes {
  spirv.target_env = #spirv.target_env<#spirv.vce<v1.0, [
    Shader,
    StorageImageExtendedFormats
  ], [
    SPV_KHR_storage_buffer_storage_class
  ]>, #spirv.resource_limits<>>
} {
  func.func @load_from_custom_layout_image_3D(%arg0: memref<2x3x4xf32, #custom, #spirv.storage_class<Image>>, %arg1: memref<2x3x4xf32, #spirv.storage_class<StorageBuffer>>) {
    %x = arith.constant 3 : index
    %y = arith.constant 2 : index
    %z = arith.constant 1 : index
    %0 = memref.load %arg0[%z, %y, %x] : memref<2x3x4xf32, #custom, #spirv.storage_class<Image>>
    memref.store %0, %arg1[%z, %y, %x] : memref<2x3x4xf32, #spirv.storage_class<StorageBuffer>>
    return
  }
}
```

Commands (direct conversion vs. normalizing the layout first with `--normalize-memrefs`):
```console
$ mlir-opt rotate-120.mlir --pass-pipeline='builtin.module(convert-memref-to-spirv{bool-num-bits=8}, cse)'
$ mlir-opt rotate-120.mlir --normalize-memrefs --lower-affine --canonicalize \
  | mlir-opt --pass-pipeline='builtin.module(convert-memref-to-spirv{bool-num-bits=8}, cse)'
```

## Expected behaviour

A memref layout map maps from the index space to the row-major storage space (last result fastest-moving), and SPIR-V image coordinates are ordered fastest-moving first (so the mapped storage coordinates are reversed).

For `#custom = (d0, d1, d2) -> (d1, d2, d0)` on indices `[1, 2, 3]` (for `memref<2x3x4xf32, #custom>`, which normalizes to storage shape `memref<3x4x2xf32>`):
- Applying `#custom` to `(1, 2, 3)` yields storage index `(2, 3, 1)` (in-bounds for `3x4x2`).
- Reversing for `spirv.ImageFetch` yields coordinates **`(1, 3, 2)`**.

Normalizing first with `--normalize-memrefs --lower-affine --canonicalize` and then running `convert-memref-to-spirv` confirms this (`%4 = 1`, `%2 = 3`, `%3 = 2`):

```mlir
    %c3 = arith.constant 3 : index
    %2 = builtin.unrealized_conversion_cast %c3 : index to i32
    %c2 = arith.constant 2 : index
    %3 = builtin.unrealized_conversion_cast %c2 : index to i32
    %c1 = arith.constant 1 : index
    %4 = builtin.unrealized_conversion_cast %c1 : index to i32
    ...
    %7 = spirv.CompositeConstruct %4, %2, %3 : (i32, i32, i32) -> vector<3xi32>
    %8 = spirv.ImageFetch %6, %7  : !spirv.image<f32, Dim3D, DepthUnknown, NonArrayed, SingleSampled, NeedSampler, R32f>, vector<3xi32> -> vector<4xf32>
```

## Actual behaviour

Direct `convert-memref-to-spirv` exits 0 without diagnostic and constructs coordinates **`(2, 1, 3)`** (`%3 = 2`, `%4 = 1`, `%2 = 3`):

```mlir
    %c3 = arith.constant 3 : index
    %2 = builtin.unrealized_conversion_cast %c3 : index to i32
    %c2 = arith.constant 2 : index
    %3 = builtin.unrealized_conversion_cast %c2 : index to i32
    %c1 = arith.constant 1 : index
    %4 = builtin.unrealized_conversion_cast %c1 : index to i32
    ...
    %7 = spirv.CompositeConstruct %3, %4, %2 : (i32, i32, i32) -> vector<3xi32>
    %8 = spirv.ImageFetch %6, %7  : !spirv.image<f32, Dim3D, DepthUnknown, NonArrayed, SingleSampled, NeedSampler, R32f>, vector<3xi32> -> vector<4xf32>
```

Notice also that for the normalized `3x4x2` image (width 2, height 4, depth 3), coordinates `(2, 1, 3)` are out of bounds in both x (2 >= 2) and z (3 >= 3).

`--convert-scf-to-spirv` installs the same pattern and produces the same wrong coordinates `(2, 1, 3)`.

Testing all three 3D layouts (the two 3-cycles and the upstream test's reversal):

| Layout | Expected (and after `--normalize-memrefs`) | `convert-memref-to-spirv` |
|---|---|---|
| `(d0, d1, d2) -> (d1, d2, d0)` | `1, 3, 2` | **`2, 1, 3`** (wrong) |
| `(d0, d1, d2) -> (d2, d0, d1)` | `2, 1, 3` | **`1, 3, 2`** (wrong) |
| `(d0, d1, d2) -> (d2, d1, d0)` (control, self-inverse) | `1, 2, 3` | `1, 2, 3` |

Every 2D permutation and every non-cyclic 3D permutation is an involution (equal to its own inverse), which is why existing tests did not catch this.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `extractLoadCoordsForComposite`, `ImageLoadOpPattern`, `"convert-memref-to-spirv" image`, `MemRefToSPIRV image layout`, and checked commits to `MemRefToSPIRV.cpp` on 2026-12-29; no report of this bug found.
- This loop was introduced in PR #160495 (`[mlir][memref-to-spirv]: Reverse Image Load Coordinates`).

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`extractLoadCoordsForComposite` states that it supports any permutation layout, then permutes `indices` as follows:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/MemRefToSPIRV/MemRefToSPIRV.cpp#L887-L909

`AffineMap::getDimPosition(idx)` returns which input dimension appears at result position `idx`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/IR/AffineMap.h#L213-L215

Writing `coords[map.getDimPosition(dim)] = indices[dim]` treats `getDimPosition(dim)` as the output position of input dimension `dim`, which computes the inverse permutation instead of the forward map. Reversing `coords` on line 909 is then applied to the wrong permutation.

**Possible fix direction (not tried):**

Change line 904 to:
```cpp
coords[dim] = indices[map.getDimPosition(dim)];
```
(or equivalently index by `map.getResultPosition(getAffineDimExpr(dim, ...))`), and add a cyclic 3D permutation test such as `(d0, d1, d2) -> (d1, d2, d0)`.

</details>
