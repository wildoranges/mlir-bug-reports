> **Draft note (delete before filing).** Draft, not filed. F620, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> **Check PR [#214173](https://github.com/llvm/llvm-project/pull/214173) before filing** (still open as of 2026-12-29): it modifies `VectorLoadOpConverter` and `VectorStoreOpConverter`. From reading its diff, it splits vector accesses under Logical addressing assuming scalar memref elements and keeps the pointer-bitcast path when pointer bitcasts are allowed; if it merges before filing, re-run on a commit containing it.
> Mid: a registered pass (`--convert-vector-to-spirv`; the same patterns are used by `--convert-gpu-to-spirv` and IREE's `iree-convert-to-spirv`) emits invalid IR on a valid `vector.load` from a memref of vectors. Missing a real producer.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][spirv] convert-vector-to-spirv emits same-type spirv.Bitcast for vector.load on memref of vectors

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

Caveats upfront:
- No real program or end-to-end compilation was found that feeds a `vector.load` on a memref with vector element types to this pass; such memrefs are typically accessed with `memref.load` in SPIR-V (though `vector.load`'s specification explicitly allows vector element types, `SPIRVTypeConverter` supports them, and `LowerVectorTransfer` can produce such `vector.load` ops).
- It fails cleanly during IR verification rather than crashing or silently miscompiling; the emitted `spirv.Bitcast` is a no-op.
- By code inspection, `VectorStoreOpConverter` (`VectorToSPIRV.cpp:867-871`) has the exact same unconditional `spirv.Bitcast` (not run).
- Open PR #214173 modifies both `VectorLoadOpConverter` and `VectorStoreOpConverter`.

`vector-element.mlir`:
```mlir
module attributes {
  spirv.target_env = #spirv.target_env<
    #spirv.vce<v1.0, [Shader], [SPV_KHR_storage_buffer_storage_class]>, #spirv.resource_limits<>>
  } {

func.func @vector_load(%arg0 : memref<4xvector<4xf32>, #spirv.storage_class<StorageBuffer>>) -> vector<4xf32> {
  %idx = arith.constant 0 : index
  %cst_0 = arith.constant 0.000000e+00 : f32
  %0 = vector.load %arg0[%idx] : memref<4xvector<4xf32>, #spirv.storage_class<StorageBuffer>>, vector<4xf32>
  return %0: vector<4xf32>
}
}
```

Command:
```console
$ mlir-opt vector-element.mlir --convert-vector-to-spirv
```

This is `@vector_load` from `mlir/test/Conversion/VectorToSPIRV/vector-to-spirv.mlir`, with only the memref element type changed from `f32` to `vector<4xf32>`. The unmodified test (with `f32` elements) exits 0.

## Expected behaviour

`VectorLoadOpConverter` omits the `spirv.Bitcast` when `accessChain` already has type `vectorPtrType` (emitting `spirv.Load` directly on `accessChain`), or rejects memrefs with vector elements via match failure.

## Actual behaviour

```
vector-element.mlir:9:8: error: result type must be different from operand type
  %0 = vector.load %arg0[%idx] : memref<4xvector<4xf32>, #spirv.storage_class<StorageBuffer>>, vector<4xf32>
       ^
vector-element.mlir:9:8: note: see current operation: %8 = "spirv.Bitcast"(%7) : (!spirv.ptr<vector<4xf32>, StorageBuffer>) -> !spirv.ptr<vector<4xf32>, StorageBuffer>
```

Running with `--verify-each=false` exits 0 and shows the redundant invalid bitcast right before a valid `spirv.Load`:
```mlir
%7 = "spirv.InBoundsAccessChain"(%0, %4, %2) : (!spirv.ptr<!spirv.struct<(!spirv.array<4 x vector<4xf32>, stride=16> [0])>, StorageBuffer>, i32, i32) -> !spirv.ptr<vector<4xf32>, StorageBuffer>
%8 = "spirv.Bitcast"(%7) : (!spirv.ptr<vector<4xf32>, StorageBuffer>) -> !spirv.ptr<vector<4xf32>, StorageBuffer>
%9 = "spirv.Load"(%8) : (!spirv.ptr<vector<4xf32>, StorageBuffer>) -> vector<4xf32>
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `VectorLoadOpConverter`, `"result type must be different from operand type" spirv` and checked commits to `VectorToSPIRV.cpp` on 2026-12-29; no report of this bug found.
- PR #214173 (open as of 2026-12-29, addressing #213192) modifies `VectorLoadOpConverter` and `VectorStoreOpConverter` to split vector accesses under the Logical addressing model. From reading its diff, it still assumes scalar memref elements on the split path and retains the pointer bitcast when pointer bitcasts are permitted.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`VectorLoadOpConverter` only skips `spirv.Bitcast` when `vectorType.getNumElements() == 1`, assuming `accessChain` always points to a scalar:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/VectorToSPIRV/VectorToSPIRV.cpp#L806-L815

When the memref element type is `vector<4xf32>`, `accessChain.getType()` is already `!spirv.ptr<vector<4xf32>, StorageBuffer>`, equal to `vectorPtrType`, so the created `spirv.Bitcast` violates `spirv::BitcastOp::verify`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/IR/CastOps.cpp#L119-L120

`VectorStoreOpConverter` has the exact same pattern (by code inspection, not run):

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/VectorToSPIRV/VectorToSPIRV.cpp#L862-L871

**Possible fix direction (not tried):**

Check `accessChain.getType() == vectorPtrType` instead of (or in addition to) `vectorType.getNumElements() == 1` in both `VectorLoadOpConverter` and `VectorStoreOpConverter` before emitting `spirv::BitcastOp`.

</details>
