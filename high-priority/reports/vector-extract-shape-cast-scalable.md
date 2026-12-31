# [fuzzer-found][mlir][vector] foldExtractFromShapeCast ignores scalable dimensions (silent miscompile for vscale > 1 and invalid IR)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

### 1. Silent miscompilation on scalar extract (`vscale > 1`)

`miscompile.mlir`:
```mlir
func.func @extract_scalar_from_flattened_scalable(%arg0: vector<2x[4]xi32>) -> i32 {
  %0 = vector.shape_cast %arg0 : vector<2x[4]xi32> to vector<[8]xi32>
  %1 = vector.extract %0[4] : i32 from vector<[8]xi32>
  return %1 : i32
}
```

Commands:
```console
$ mlir-opt miscompile.mlir --canonicalize
$ mlir-opt miscompile.mlir --convert-vector-to-llvm
```

### 2. Invalid IR on sub-vector extract (also triggered by `--arm-sve-legalize-vector-storage`)

`invalid.mlir`:
```mlir
func.func @fold_extract_shapecast(%arg0: vector<5x1x3x[2]xf32>) -> vector<2xf32> {
  %0 = vector.shape_cast %arg0 : vector<5x1x3x[2]xf32> to vector<[15]x2xf32>
  %1 = vector.extract %0[5] : vector<2xf32> from vector<[15]x2xf32>
  return %1 : vector<2xf32>
}
```

`arm_sve_producer.mlir`:
```mlir
func.func @read_and_extract_row(%mem: memref<2x?x2xf32>, %c0: index) -> vector<2xf32> {
  %pad = arith.constant 0.0 : f32
  %0 = vector.transfer_read %mem[%c0, %c0, %c0], %pad {in_bounds = [true, true, true]} : memref<2x?x2xf32>, vector<2x[1]x2xf32>
  %1 = vector.extract %0[1, 0] : vector<2xf32> from vector<2x[1]x2xf32>
  return %1 : vector<2xf32>
}
```

Commands:
```console
$ mlir-opt invalid.mlir --canonicalize
$ mlir-opt arm_sve_producer.mlir --arm-sve-legalize-vector-storage
```

`invalid.mlir` is reduced from `@fold_extract_shapecast` in `mlir/test/Dialect/Vector/canonicalize.mlir` by making the trailing source dimension and leading cast dimension scalable.

## Expected behaviour

- In `miscompile.mlir`, `%arg0` has 2 rows of `4 * vscale` elements, and `%0` flattens row 0 into lanes `[0, 4 * vscale)` and row 1 into lanes `[4 * vscale, 8 * vscale)`. When `vscale = 2` and row 0 is `[0..7]`, row 1 is `[8..15]`, `%0[4]` is element **`4`** (`%arg0[0, 4]`), NOT `%arg0[1, 0]` (`8`). Because the row stride `4 * vscale` depends on `vscale`, `foldExtractFromShapeCast` must not fold `%1` into `vector.extract %arg0[1, 0]`.
- In `invalid.mlir` and `arm_sve_producer.mlir`, `foldExtractFromShapeCast` must not fold an extraction of fixed `vector<2xf32>` through a `vector.shape_cast` whose source trailing dimension is scalable `vector<[2]xf32>`.

## Actual behaviour

For `miscompile.mlir`, both `--canonicalize` and `--convert-vector-to-llvm` fold `%1` into `vector.extract %arg0[1, 0]`:
```mlir
func.func @extract_scalar_from_flattened_scalable(%arg0: vector<2x[4]xi32>) -> i32 {
  %0 = vector.extract %arg0[1, 0] : i32 from vector<2x[4]xi32>
  return %0 : i32
}
```
Under `--convert-vector-to-llvm`, this lowers to `llvm.extractvalue %0[1]` followed by `llvm.extractelement %1[0]` — reading flat index `4 * vscale` (`8` when `vscale = 2`) instead of index `4`. By contrast, if the index is passed dynamically (`%idx: index`), `foldExtractFromShapeCast` does not fire and `--convert-vector-to-llvm` lowers the `vector.shape_cast` with `llvm.intr.vector.insert %row0, %poison[0]` and `llvm.intr.vector.insert %row1, %4[4]` before `llvm.extractelement %6[%idx]`, which reads element `4` when `%idx = 4` and `vscale = 2`. The reverse cast (`vector<[8]xi32> -> vector<2x[4]xi32> -> extract[1, 0]`) has the symmetric bug: it folds to `vector.extract %arg0[4]`, reading index `4` instead of `4 * vscale`.

I lowered both directions with `--convert-vector-to-llvm=enable-arm-sve` and the other conversions to LLVM and ran them on an emulated AArch64 machine with SVE (`qemu-aarch64 -cpu max,sve-max-vq=1|2|4`), on lanes that hold their own position (0, 1, 2, ..):

| `vscale` | element 4 of the flattened vector: constant index / the index as an argument (not folded) | row 1, lane 0: extracted at once / after passing the cast vector through a call (not folded) |
|---|---|---|
| 1 | 4 / 4 | 4 / 4 |
| 2 | **8** / 4 | **4** / 8 |
| 4 | **16** / 4 | **4** / 16 |

For `invalid.mlir --canonicalize` and `arm_sve_producer.mlir --arm-sve-legalize-vector-storage` (where `LegalizeTransferRead` creates `vector.shape_cast : vector<2x[2]xf32> to vector<2x[1]x2xf32>` and the greedy driver immediately invokes `ExtractOp::fold`), `mlir-opt` fails verification:
```
error: 'vector.extract' op inferred type(s) 'vector<[2]xf32>' are incompatible with return type(s) of operation 'vector<2xf32>'
error: 'vector.extract' op failed to infer returned types
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the high-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/high-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `foldExtractFromShapeCast`, `vector.extract vector.shape_cast scalable`, `shape_cast extract canonicalize scalable`, and `"vector.extract" "incompatible with return type" scalable` on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

1. `foldExtractFromShapeCast` checks trailing dimension equality using only static sizes (`getDimReverse`) without comparing `getScalableDims()`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/IR/VectorOps.cpp#L2020-L2031

2. It then linearizes `extractedPos` and delinearizes into `newPosition` using static base-size strides, ignoring that any scalable dimension has runtime extent `base * vscale`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/IR/VectorOps.cpp#L2032-L2063

(Note: `isBroadcastLike` / `foldExtractFromBroadcast` nearby at `VectorOps.cpp:1864-1959` has a similar missing scalable-dim check for `vector.shape_cast` such as `vector<[2]xf32> -> vector<[1]x2xf32>`.)

**Possible fix direction (not tried):**

In `foldExtractFromShapeCast`, compare both dimension sizes and scalable flags for the trailing `destinationRank` dimensions, and bail out (return `Value()`) whenever scalable dimensions prevent the linearized/delinearized index mapping from being invariant across `vscale` (or conservatively bail out when either the `shape_cast` source or result is scalable unless only the outermost dimension is scalable and preserved across the cast).

</details>
