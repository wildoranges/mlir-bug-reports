> **Draft note (delete before filing).** Draft, not filed. F548, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `convert-vector-to-arm-sme` is a production pass run by IREE's ArmSME CPU lowering pipeline (`--iree-codegen-llvmcpu-lowering-pipeline=enable-arm-sme`) and fails on ordinary 3D memrefs; upstream `--fold-memref-alias-ops` also produces such 3D `vector.load`/`vector.store` ops from valid 2D rank-reducing `memref.subview` ops. However, the 2D `vector.load`/`vector.store` before folding is hand-written and IREE schedules `fold-memref-alias-ops` after `convert-vector-to-arm-sme`; that decides the tier.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][ArmSME] convert-vector-to-arm-sme emits invalid arm_sme.tile_load and arm_sme.tile_store for 3D+ memrefs

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`load-3d-memref.mlir`:
```mlir
func.func @vector_load_f16(%arg0 : memref<?x?x?xf16>) -> vector<[8]x[8]xf16> {
  %c0 = arith.constant 0 : index
  %tile = vector.load %arg0[%c0, %c0, %c0] : memref<?x?x?xf16>, vector<[8]x[8]xf16>
  return %tile : vector<[8]x[8]xf16>
}
```

`store-3d-memref.mlir`:
```mlir
func.func @vector_store_i8(%arg0 : memref<?x?x?xi8>) {
  %c0 = arith.constant 0 : index
  %tile = arm_sme.get_tile : vector<[16]x[16]xi8>
  vector.store %tile, %arg0[%c0, %c0, %c0] : memref<?x?x?xi8>, vector<[16]x[16]xi8>
  return
}
```

Commands:
```console
$ mlir-opt load-3d-memref.mlir --pass-pipeline='builtin.module(convert-vector-to-arm-sme)'
$ mlir-opt store-3d-memref.mlir --pass-pipeline='builtin.module(convert-vector-to-arm-sme)'
```

These are `@vector_load_f16` and `@vector_store_i8` from `mlir/test/Conversion/VectorToArmSME/vector-to-arm-sme.mlir`, changed only from 2D memrefs (`memref<?x?x...>`) to 3D memrefs (`memref<?x?x?x...>`) with a third `%c0` index.

The same 3D `vector.load` / `vector.store` can also be produced from a valid 2D rank-reducing `memref.subview` by running `--fold-memref-alias-ops` beforehand:

`subview-load.mlir`:
```mlir
func.func @subview_load_f16(%arg0 : memref<4x?x?xf16>, %batch : index, %m : index, %n : index) -> vector<[8]x[8]xf16> {
  %c0 = arith.constant 0 : index
  %sub = memref.subview %arg0[%batch, 0, 0] [1, %m, %n] [1, 1, 1]
      : memref<4x?x?xf16> to memref<?x?xf16, strided<[?, 1], offset: ?>>
  %tile = vector.load %sub[%c0, %c0] : memref<?x?xf16, strided<[?, 1], offset: ?>>, vector<[8]x[8]xf16>
  return %tile : vector<[8]x[8]xf16>
}
```

```console
$ mlir-opt subview-load.mlir --pass-pipeline='builtin.module(func.func(fold-memref-alias-ops),convert-vector-to-arm-sme)'
```

## Expected behaviour

`vector.load` and `vector.store` legally allow memrefs of rank greater than or equal to the vector rank (as well as vector-typed memref elements). Because `convert-vector-to-arm-sme` runs greedy pattern rewrites and `arm_sme.tile_load` / `arm_sme.tile_store` only accept 2D memrefs with scalar elements, the patterns should fail to match and leave unsupported ops unconverted (as `TransferReadToArmSMELowering` and `TransferWriteToArmSMELowering` do for 3D memrefs), rather than emitting verifier-rejected IR.

## Actual behaviour

For `load-3d-memref.mlir`:
```
error: 'arm_sme.tile_load' op operand #0 must be 2D memref of any non-token type values, but got 'memref<?x?x?xf16>'
```

For `store-3d-memref.mlir`:
```
error: 'arm_sme.tile_store' op operand #1 must be 2D memref of any non-token type values, but got 'memref<?x?x?xi8>'
```

For `subview-load.mlir` with `--pass-pipeline='builtin.module(func.func(fold-memref-alias-ops),convert-vector-to-arm-sme)'` (whereas `convert-vector-to-arm-sme` alone succeeds):
```
error: 'arm_sme.tile_load' op operand #0 must be 2D memref of any non-token type values, but got 'memref<4x?x?xf16>'
```

With `--verify-each=false`, the pass exits 0 and emits the invalid `arm_sme.tile_load` / `arm_sme.tile_store`. Running on a 2D memref with vector element type (`memref<?x?xvector<[8]x[8]xf16>>`) similarly emits an invalid `arm_sme.tile_load` failing `AllElementTypesMatch`:
```
error: 'arm_sme.tile_load' op failed to verify that all of {result, base} have same element type
```

IREE's ArmSME CPU lowering pipeline (`iree-opt --iree-codegen-llvmcpu-lowering-pipeline=enable-arm-sme`, checked on IREE `d7527a5cff72`) hits the same errors on `load-3d-memref.mlir` and `store-3d-memref.mlir`, while succeeding on the 2D `vector.store` control.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `"VectorLoadToArmSMELowering" OR "VectorStoreToArmSMELowering"`, `"convert-vector-to-arm-sme" "vector.load" OR "vector.store"`, `"arm_sme.tile_load" "2D memref" OR rank`, `"arm_sme.tile_store" memref OR rank`, and `"VectorToArmSME" memref rank OR 2D` on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

Both `VectorLoadToArmSMELowering` and `VectorStoreToArmSMELowering` check only `arm_sme::isValidSMETileVectorType(...)` and forward `getBase()` and `getIndices()` directly to `arm_sme::TileLoadOp` / `arm_sme::TileStoreOp`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/VectorToArmSME/VectorToArmSME.cpp#L169-L198

However, `arm_sme.tile_load` and `arm_sme.tile_store` restrict `$base` to `MemRefRankOf<[AnyType], [2]>` with matching scalar element type (`AllElementTypesMatch`):

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/ArmSME/IR/ArmSMEOps.td#L372-L374
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/ArmSME/IR/ArmSMEOps.td#L448-L450

**Possible fix direction (not tried):**

In both `VectorLoadToArmSMELowering` and `VectorStoreToArmSMELowering`, return `failure()` unless `getMemRefType().getRank() == 2` and `getMemRefType().getElementType() == getVectorType().getElementType()`.

</details>
