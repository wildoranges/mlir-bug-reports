> **Draft note (delete before filing).** Draft, not filed. F463, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `expand-strided-metadata` is in the GPU and sparse pipelines and asserts on valid IR. onnx-mlir writes a `memref.reinterpret_cast` of a tiled memref (run on one of its tests), but its pipeline runs `normalize-memrefs` before these patterns. No pipeline was found that brings such IR to this pass.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][memref] expand-strided-metadata asserts on a memref.reinterpret_cast whose source has a tiled layout ("could not get offset from type")

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`subview.mlir`:
```mlir
#map = affine_map<(d0, d1, d2) -> (d0, d2 floordiv 64, 0, d1 floordiv 32, d1 mod 32, d2 mod 64)>
func.func @first_vector_of_a_stick(%arg0: memref<16x8x128xf16, #map>, %tile: index) -> memref<1x8xf16, strided<[64, 1], offset: ?>> {
  %sticks = memref.reinterpret_cast %arg0 to offset: [0], sizes: [2, 64], strides: [64, 1] : memref<16x8x128xf16, #map> to memref<2x64xf16>
  %vector = memref.subview %sticks[%tile, 0] [1, 8] [1, 1] : memref<2x64xf16> to memref<1x8xf16, strided<[64, 1], offset: ?>>
  return %vector : memref<1x8xf16, strided<[64, 1], offset: ?>>
}
```

Command:
```console
$ mlir-opt subview.mlir --expand-strided-metadata
```

`@extract_strided_metadata_of_reinterpret_cast` of `mlir/test/Dialect/MemRef/expand-strided-metadata.mlir` gives the same assertion when the source of its `memref.reinterpret_cast` has the type `memref<?x?xi32, affine_map<(d0, d1) -> (d0 floordiv 32, d1 floordiv 64, d0 mod 32, d1 mod 64)>>`. I ran both on the commit above.

The `memref.reinterpret_cast` in `subview.mlir` is the one that onnx-mlir creates in `--zlow-stick-expansion` (checked with onnx-mlir `7c83c0353aa5`). Its pipeline removes the layout with `normalize-memrefs` before it uses these patterns.

## Expected behaviour

The pass keeps the `memref.extract_strided_metadata` on the result of the `memref.reinterpret_cast`, as it does for an unranked source. `@extract_strided_metadata_of_reinterpret_cast_unranked` in the same test file checks this, because "Unranked memrefs cannot feed into extract_strided_metadata operations". The same holds for a layout that is not strided. Without the layout, `subview.mlir` is expanded correctly.

## Actual behaviour

```
MemRefOps.cpp:1583: OpFoldResult mlir::memref::ExtractStridedMetadataOp::getConstifiedMixedOffset(): Assertion `succeeded(status) && "could not get offset from type"' failed.
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ExtractStridedMetadataOpReinterpretCastFolder`, `"could not get offset from type"`, `expand-strided-metadata crash`, `extract_strided_metadata reinterpret_cast non-strided layout`, `expand-strided-metadata assertion affine_map layout`, `memref.reinterpret_cast tiled layout`, `"must be strided memref"`, `reinterpret_cast floordiv memref` on 2026-12-28; no report of this bug found.
- #232662 (open) is another assertion in this pass, on a rank-reducing `memref.subview`.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The pattern checks with `inferReturnTypes` whether the source of the `memref.reinterpret_cast` is suitable, and then creates the new op on it:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/MemRef/Transforms/ExpandStridedMetadata.cpp#L956-L972

`inferReturnTypes` fails only for an unranked source:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/MemRef/IR/MemRefOps.cpp#L1467-L1473

`memref.extract_strided_metadata` takes only strided memrefs. The new op is folded before it is verified, and the folder asserts.

**Possible fix direction (not tried):**

Also return failure when the type of the source is not strided (`MemRefType::isStrided()`).

</details>
