# [fuzzer-found][mlir][vector] isBroadcastLike and foldExtractFromBroadcast ignore scalable dimensions (silent miscompile for vscale > 1 and invalid IR)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

### 1. Silent miscompilation on `vector.broadcast` (`vscale > 1`)

`broadcast_miscompile.mlir`:
```mlir
func.func @broadcast_silent_wrong_scalar(%arg0: vector<[1]xi32>, %idx: index) -> i32 {
  %b = vector.broadcast %arg0 : vector<[1]xi32> to vector<2x[1]xi32>
  %e = vector.extract %b[0, %idx] : i32 from vector<2x[1]xi32>
  return %e : i32
}
```

Commands:
```console
$ mlir-opt broadcast_miscompile.mlir --canonicalize
$ mlir-opt broadcast_miscompile.mlir --convert-vector-to-llvm
```

### 2. Invalid IR on `vector.broadcast` sub-vector extract

`broadcast_invalid.mlir`:
```mlir
func.func @broadcast_invalid_subvec(%arg0: vector<3x1xf32>) -> vector<[1]xf32> {
  %b = vector.broadcast %arg0 : vector<3x1xf32> to vector<2x3x[1]xf32>
  %e = vector.extract %b[0, 1] : vector<[1]xf32> from vector<2x3x[1]xf32>
  return %e : vector<[1]xf32>
}
```

Command:
```console
$ mlir-opt broadcast_invalid.mlir --canonicalize
```

### 3. Triggered directly by `--arm-sve-legalize-vector-storage` (both invalid IR and silent miscompilation)

`arm_sve_invalid.mlir`:
```mlir
func.func @arm_sve_2d(%mem: memref<?x2xf32>, %c0: index) -> vector<2xf32> {
  %pad = arith.constant 0.0 : f32
  %v = vector.transfer_read %mem[%c0, %c0], %pad {in_bounds = [true, true]} : memref<?x2xf32>, vector<[1]x2xf32>
  %e = vector.extract %v[0] : vector<2xf32> from vector<[1]x2xf32>
  return %e : vector<2xf32>
}
```

`arm_sve_miscompile.mlir`:
```mlir
func.func @arm_sve_2d_silent(%mem: memref<?x2xi32>, %c0: index, %i: index) -> i32 {
  %pad = arith.constant 0 : i32
  %v = vector.transfer_read %mem[%c0, %c0], %pad {in_bounds = [true, true]} : memref<?x2xi32>, vector<[1]x2xi32>
  %e = vector.extract %v[%i, 0] : i32 from vector<[1]x2xi32>
  return %e : i32
}
```

Commands:
```console
$ mlir-opt arm_sve_invalid.mlir --arm-sve-legalize-vector-storage
$ mlir-opt arm_sve_miscompile.mlir --arm-sve-legalize-vector-storage
```

## Expected behaviour

- In `broadcast_miscompile.mlir`, `%arg0` has `vscale` elements (e.g. `[10, 20]` when `vscale = 2`), so `%b` has shape `2 x vscale` with rows `[10, 20]` and `[10, 20]`. Extracting `[0, %idx]` must preserve `%idx` and fold to `vector.extract %arg0[%idx]`, returning `20` when `%idx = 1` (just as it does for `vector<[2]xi32>`). As documented for `vector.broadcast`, a scalable dimension `[1]` has runtime size `vscale` and is not a broadcast singleton dimension.
- In `broadcast_invalid.mlir`, the trailing dimension is stretched from fixed `1` to scalable `[1]` (`isBroadcastableTo`, which the verifier uses, says `1 -> [N] is fine`), so `foldExtractFromBroadcast` must not fold `%e` to `vector.extract %arg0[1]`.
- In `arm_sve_invalid.mlir` and `arm_sve_miscompile.mlir`, `LegalizeTransferRead` rewrites the read to `vector.transfer_read ... : vector<[2]xT>` followed by `vector.shape_cast %1 : vector<[2]xT> to vector<[1]x2xT>`. Because `[1]` is scalable and the trailing dimension changes from scalable `[2]` to fixed `2`, `isBroadcastLike` must return `false`: `arm_sve_invalid.mlir` must not produce an invalid `vector.extract`, and `arm_sve_miscompile.mlir` must not drop `%i`.

## Actual behaviour

For `broadcast_miscompile.mlir`, both `--canonicalize` and `--convert-vector-to-llvm` silently replace `%idx` with `0`:
```mlir
func.func @broadcast_silent_wrong_scalar(%arg0: vector<[1]xi32>, %arg1: index) -> i32 {
  %0 = vector.extract %arg0[0] : i32 from vector<[1]xi32>
  return %0 : i32
}
```
Under `--convert-vector-to-llvm`, this lowers to `llvm.extractelement %arg0[%0 : i64]` with `%0 = 0`, always returning lane 0 (`10` instead of `20` when `vscale = 2, %idx = 1`).

For `broadcast_invalid.mlir --canonicalize`, `mlir-opt` fails verification:
```text
error: 'vector.extract' op inferred type(s) 'vector<1xf32>' are incompatible with return type(s) of operation 'vector<[1]xf32>'
error: 'vector.extract' op failed to infer returned types
```

For `arm_sve_invalid.mlir --arm-sve-legalize-vector-storage`, `mlir-opt` fails verification with:
```text
error: 'vector.extract' op inferred type(s) 'vector<[2]xf32>' are incompatible with return type(s) of operation 'vector<2xf32>'
error: 'vector.extract' op failed to infer returned types
```

For `arm_sve_miscompile.mlir --arm-sve-legalize-vector-storage`, the pass exits 0 but silently drops `%i` and folds the extract to lane 0 (`vector.extract %1[0] : i32 from vector<[2]xi32>`), always reading element `[0, 0]` instead of `[%i, 0]` when `vscale > 1`.

I lowered both silent cases with `--arm-sve-legalize-vector-storage --convert-vector-to-llvm=enable-arm-sve` and the other conversions to LLVM and ran them on an emulated AArch64 machine with SVE (`qemu-aarch64 -cpu max,sve-max-vq=1|2|4`), on memory that holds 10, 11, 12, ..:

| `vscale` | index | broadcast, then `[0, %idx]` / the same lane without the broadcast | `vector.transfer_read`, then `[%i, 0]` / the same element by `memref.load` |
|---|---|---|---|
| 1 | 0 | 10 / 10 | 10 / 10 |
| 2 | 1 | **10** / 11 | **10** / 12 |
| 4 | 3 | **10** / 13 | **10** / 16 |

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the high-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/high-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `foldExtractFromBroadcast`, `isBroadcastLike scalable`, `vector.extract vector.broadcast scalable`, `"foldExtractFromBroadcast" scalable`, and `vector.broadcast vector.extract "incompatible with return type"` on 2026-12-29; no report of this bug found. (Open PR #256644 introduces an `isNonScalableUnitDim` helper for other patterns in `VectorOps.cpp`, but does not touch `isBroadcastLike` or `foldExtractFromBroadcast`.)

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

1. `isBroadcastLike` checks only the numeric suffix `dstShape.take_back(srcRank) == srcShape` without comparing scalable flags or ensuring that prepended dimensions are non-scalable unit dimensions (so `vector<[2]xT> -> vector<[1]x2xT>` is falsely accepted):

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/IR/VectorOps.cpp#L1864-L1881

2. `foldExtractFromBroadcast` checks trailing dimensions using only `getShape()` without comparing `getScalableDims()`, allowing fixed `vector<1xf32>` vs scalable `vector<[1]xf32>` (and `vector<[2]xf32>` vs `vector<2xf32>`) to fold into a type-mismatched `vector.extract`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/IR/VectorOps.cpp#L1938-L1940

3. `foldExtractFromBroadcast` checks `size == 1` without checking `!inputType.getScalableDims()[i]`, treating scalable dimension `[1]` as a fixed unit dimension and replacing its dynamic index with `0`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/IR/VectorOps.cpp#L1949-L1951

**Possible fix direction (not tried):**

1. In `isBroadcastLike`, also check `dstType.getScalableDims().take_back(srcRank) == srcType.getScalableDims()` and verify that all prepended leading dimensions are non-scalable (`!llvm::is_contained(dstType.getScalableDims().drop_back(srcRank), true)`), or delegate to `ShapeCastOp::isBroadcastLike()` (after also verifying its leading unit dims are non-scalable).
2. In `foldExtractFromBroadcast`, compare both shapes and scalable flags on the trailing `extractRank` dimensions (`extractType.getShape() != inputShape.take_back(extractRank) || extractType.getScalableDims() != inputType.getScalableDims().take_back(extractRank)`).
3. In the position-mapping loop of `foldExtractFromBroadcast`, only substitute `zero` when `size == 1 && !inputType.getScalableDims()[i]`.

</details>
