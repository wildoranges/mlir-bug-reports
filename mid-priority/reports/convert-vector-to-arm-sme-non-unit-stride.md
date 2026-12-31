> **Draft note (delete before filing).** Draft, not filed. F599, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: a registered pass (`convert-vector-to-arm-sme`, also used in IREE's AArch64 `+sme` CPU pipeline) emits verifier-invalid `arm_sme.tile_load` and `arm_sme.tile_store` ops on valid `vector.transfer_read` / `vector.transfer_write` ops over a memref whose innermost stride is dynamic.
> Important caveat before filing: PR #214959 added the `isLastDimUnitStride()` verifiers on `arm_sme.tile_load` / `tile_store` and explicitly commented in two ArmSME integration tests (`matmul.mlir`, `multi-tile-matmul-mixed-types.mlir`) that unit stride is a "requirement" of vector-to-ArmSME lowering, updating the tests to use `IdentityLayoutMap`. Upstream maintainers may consider the verifier diagnostic sufficient rather than wanting the conversion patterns to decline non-unit-stride memrefs.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][ArmSME] convert-vector-to-arm-sme emits invalid arm_sme.tile_load and arm_sme.tile_store when the memref last dimension is not unit-stride

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

Caveats up front:
- Upstream is aware that non-unit-stride memrefs fail during ArmSME lowering: PR #214959 added the `isLastDimUnitStride()` verifier checks on `arm_sme.tile_load` and `arm_sme.tile_store`, and added comments in `mlir/test/Integration/Dialect/Linalg/CPU/ArmSME/matmul.mlir` (lines 70–74) and `multi-tile-matmul-mixed-types.mlir` (lines 87–91) describing unit stride on the most minor dimension as "vector-to-ArmSME lowering's requirement". If the verifier error is considered the intended behaviour, this issue can be closed as working as intended; this report is about the conversion patterns emitting verifier-invalid IR rather than returning match failure.
- With verification enabled, the symptom is a clean verifier error (exit 1), not a crash or observed miscompilation (contiguous access when verification is disabled is inferred from the op semantics, not executed).
- Upstream only includes `convert-vector-to-arm-sme` in the test pipeline `--test-lower-to-arm-sme`. No real end-to-end program was shown to reach this failure.
- The reproducer below consists of the two functions `@transfer_read_with_mask_memref_only_unit_dims` and `@transfer_write_with_mask_memref_only_unit_dims` produced by running `mlir/test/Dialect/Vector/vector-transfer-drop-unit-dims-patterns.mlir` through its own `--transform-interpreter` RUN line (where `memref.subview` drops leading unit dims and leaves a dynamic innermost stride `s2`).

`arm_sme_stride.mlir`:
```mlir
func.func @transfer_read_with_mask_memref_only_unit_dims(%arg0: memref<1x1x?x?xf32, strided<[?, ?, ?, ?], offset: ?>>, %arg1: index, %arg2: index) -> vector<[4]x[4]xf32> {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %cst = arith.constant 0.000000e+00 : f32
  %mask = vector.create_mask %arg1, %arg2 : vector<[4]x[4]xi1>
  %d2 = memref.dim %arg0, %c2 : memref<1x1x?x?xf32, strided<[?, ?, ?, ?], offset: ?>>
  %d3 = memref.dim %arg0, %c3 : memref<1x1x?x?xf32, strided<[?, ?, ?, ?], offset: ?>>
  %subview = memref.subview %arg0[0, 0, 0, 0] [1, 1, %d2, %d3] [1, 1, 1, 1] : memref<1x1x?x?xf32, strided<[?, ?, ?, ?], offset: ?>> to memref<?x?xf32, affine_map<(d0, d1)[s0, s1, s2] -> (d0 * s1 + s0 + d1 * s2)>>
  %res = vector.transfer_read %subview[%c0, %c0], %cst, %mask {in_bounds = [true, true]} : memref<?x?xf32, affine_map<(d0, d1)[s0, s1, s2] -> (d0 * s1 + s0 + d1 * s2)>>, vector<[4]x[4]xf32>
  return %res : vector<[4]x[4]xf32>
}

func.func @transfer_write_with_mask_memref_only_unit_dims(%arg0: memref<1x1x?x?xf32, strided<[?, ?, ?, ?], offset: ?>>, %arg1: vector<[4]x[4]xf32>, %arg2: index, %arg3: index) {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %mask = vector.create_mask %arg2, %arg3 : vector<[4]x[4]xi1>
  %d2 = memref.dim %arg0, %c2 : memref<1x1x?x?xf32, strided<[?, ?, ?, ?], offset: ?>>
  %d3 = memref.dim %arg0, %c3 : memref<1x1x?x?xf32, strided<[?, ?, ?, ?], offset: ?>>
  %subview = memref.subview %arg0[0, 0, 0, 0] [1, 1, %d2, %d3] [1, 1, 1, 1] : memref<1x1x?x?xf32, strided<[?, ?, ?, ?], offset: ?>> to memref<?x?xf32, affine_map<(d0, d1)[s0, s1, s2] -> (d0 * s1 + s0 + d1 * s2)>>
  vector.transfer_write %arg1, %subview[%c0, %c0], %mask {in_bounds = [true, true]} : vector<[4]x[4]xf32>, memref<?x?xf32, affine_map<(d0, d1)[s0, s1, s2] -> (d0 * s1 + s0 + d1 * s2)>>
  return
}
```

Command:
```console
$ mlir-opt arm_sme_stride.mlir --convert-vector-to-arm-sme
```

## Expected behaviour

`vector.transfer_read` and `vector.transfer_write` accept memrefs with arbitrary (including dynamic) strides. Because `arm_sme.tile_load` and `arm_sme.tile_store` require `isLastDimUnitStride()`, `TransferReadToArmSMELowering` and `TransferWriteToArmSMELowering` should return match failure when the memref's innermost stride is not statically 1, leaving the transfer ops intact rather than emitting verifier-invalid IR.

## Actual behaviour

The patterns succeed and create `arm_sme.tile_load` and `arm_sme.tile_store` ops that immediately fail verification:

```
arm_sme_stride.mlir:10:10: error: 'arm_sme.tile_load' op most minor dimension of memref must have unit stride
  %res = vector.transfer_read %subview[%c0, %c0], %cst, %mask {in_bounds = [true, true]} : memref<?x?xf32, affine_map<(d0, d1)[s0, s1, s2] -> (d0 * s1 + s0 + d1 * s2)>>, vector<[4]x[4]xf32>
         ^
arm_sme_stride.mlir:10:10: note: see current operation: %8 = "arm_sme.tile_load"(%7, %0, %0, %3, %4) <{layout = #arm_sme.layout<horizontal>, operandSegmentSizes = array<i32: 1, 2, 1, 1>}> : (memref<?x?xf32, affine_map<(d0, d1)[s0, s1, s2] -> (d0 * s1 + s0 + d1 * s2)>>, index, index, f32, vector<[4]x[4]xi1>) -> vector<[4]x[4]xf32>
arm_sme_stride.mlir:22:3: error: 'arm_sme.tile_store' op most minor dimension of memref must have unit stride
  vector.transfer_write %arg1, %subview[%c0, %c0], %mask {in_bounds = [true, true]} : vector<[4]x[4]xf32>, memref<?x?xf32, affine_map<(d0, d1)[s0, s1, s2] -> (d0 * s1 + s0 + d1 * s2)>>
  ^
arm_sme_stride.mlir:22:3: note: see current operation: "arm_sme.tile_store"(%arg1, %6, %0, %0, %3) <{layout = #arm_sme.layout<horizontal>, operandSegmentSizes = array<i32: 1, 1, 2, 1>}> : (vector<[4]x[4]xf32>, memref<?x?xf32, affine_map<(d0, d1)[s0, s1, s2] -> (d0 * s1 + s0 + d1 * s2)>>, index, index, vector<[4]x[4]xi1>) -> ()
```

Running with `--verify-each=false` exits 0 with the invalid `arm_sme.tile_load` and `arm_sme.tile_store` ops in the output. Running `--test-lower-to-arm-sme` produces the same two verifier errors. Unit-stride controls (such as `@transfer_write_2d_with_mask_f64` from `mlir/test/Conversion/VectorToArmSME/vector-to-arm-sme.mlir`) succeed with exit code 0.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `TransferReadToArmSMELowering stride`, `"most minor dimension of memref must have unit stride"`, `convert-vector-to-arm-sme stride`, `arm_sme.tile_load unit stride`, and checked commits to `mlir/lib/Conversion/VectorToArmSME/VectorToArmSME.cpp` on 2026-12-29; no report asking the conversion patterns to check `isLastDimUnitStride()` was found.
- Related PR: PR #214959 (merged 2026-08-13) added the `isLastDimUnitStride()` verifier checks on `arm_sme.tile_load` and `arm_sme.tile_store` and updated two ArmSME integration tests, without modifying `TransferReadToArmSMELowering` or `TransferWriteToArmSMELowering`.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`TransferReadToArmSMELowering::matchAndRewriteMaskableOp` checks that the base operand is a `MemRefType`, along with rank, SME tile vector type, masking, bounds, and permutation map, but does not check `isLastDimUnitStride()` before creating `arm_sme::TileLoadOp`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/VectorToArmSME/VectorToArmSME.cpp#L64-L98

`TransferWriteToArmSMELowering::matchAndRewriteMaskableOp` has the same omission before creating `arm_sme::TileStoreOp`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/VectorToArmSME/VectorToArmSME.cpp#L140-L165

Both target ops enforce `isLastDimUnitStride()` in their verifiers:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/ArmSME/IR/ArmSME.cpp#L54-L64

**Possible fix direction (not tried):**

Check `memRefType.isLastDimUnitStride()` in both `TransferReadToArmSMELowering` and `TransferWriteToArmSMELowering` and return `rewriter.notifyMatchFailure(...)` if it is false.

</details>
