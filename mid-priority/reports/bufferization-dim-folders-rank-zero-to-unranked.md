> **Draft note (delete before filing).** Draft, not filed. F019, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `--canonicalize` produces verifier-invalid IR on inputs that pass verification. The inputs are hand-written; no pass or frontend was found that creates `bufferization.to_buffer` or `bufferization.to_tensor` between a rank-0 type and an unranked type.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][bufferization] DimOfCastOp and DimOfToTensorFolder emit invalid tensor.dim/memref.dim on rank-0 operands during --canonicalize

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`to-buffer-dim.mlir`:
```mlir
func.func @f(%t: tensor<f32>, %i: index) -> index {
  %b = bufferization.to_buffer %t : tensor<f32> to memref<*xf32>
  %d = memref.dim %b, %i : memref<*xf32>
  return %d : index
}
```

`to-tensor-dim.mlir`:
```mlir
func.func @f(%m: memref<f32>, %i: index) -> index {
  %t = bufferization.to_tensor %m : memref<f32> to tensor<*xf32>
  %d = tensor.dim %t, %i : tensor<*xf32>
  return %d : index
}
```

Commands:
```console
$ mlir-opt to-buffer-dim.mlir -o /dev/null
$ mlir-opt to-buffer-dim.mlir --canonicalize
$ mlir-opt to-tensor-dim.mlir -o /dev/null
$ mlir-opt to-tensor-dim.mlir --canonicalize
```

Both inputs are hand-written; no existing pass or frontend was found that creates `bufferization.to_buffer` or `bufferization.to_tensor` converting between a rank-0 type and an unranked type.

## Expected behaviour

Either `--canonicalize` leaves the `memref.dim` / `tensor.dim` operation unchanged when the underlying operand is a rank-0 tensor or memref (which `tensor.dim` and `memref.dim` reject), or `bufferization.to_buffer` / `bufferization.to_tensor` verification rejects converting between a rank-0 type and an unranked type in the first place.

## Actual behaviour

Both inputs parse and verify cleanly (`mlir-opt ... -o /dev/null` exits 0), then `--canonicalize` emits invalid IR:

`to-buffer-dim.mlir`:
```
to-buffer-dim.mlir:3:8: error: 'tensor.dim' op operand #0 must be non-0-ranked or unranked tensor, but got 'tensor<f32>'
  %d = memref.dim %b, %i : memref<*xf32>
       ^
to-buffer-dim.mlir:3:8: note: see current operation: %0 = "tensor.dim"(%arg0, %arg1) : (tensor<f32>, index) -> index
```

`to-tensor-dim.mlir`:
```
to-tensor-dim.mlir:3:8: error: 'memref.dim' op operand #0 must be unranked.memref of any non-token type values or non-0-ranked.memref of any non-token type values, but got 'memref<f32>'
  %d = tensor.dim %t, %i : tensor<*xf32>
       ^
to-tensor-dim.mlir:3:8: note: see current operation: %0 = "memref.dim"(%arg0, %arg1) : (memref<f32>, index) -> index
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `"DimOfCastOp"`, `"DimOfToTensorFolder"`, `bufferization to_buffer "tensor.dim" canonicalize`, `bufferization to_tensor "memref.dim" canonicalize`, `"verifyCompatibleBufferType"` on 2026-12-29; no report of this bug found. Open PR #187286 only adds expand/collapse dim folders in `TensorOps.cpp`.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`DimOfToTensorFolder` replaces `tensor.dim` of a `bufferization.to_tensor` with `memref.dim` of the source buffer without checking that the buffer type is an unranked or non-0-ranked `BaseMemRefType`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Bufferization/IR/BufferizationOps.cpp#L557-L570

Symmetrically, `DimOfCastOp` replaces `memref.dim` of a `bufferization.to_buffer` with `tensor.dim` of the source tensor without checking that the tensor type is an unranked or non-0-ranked `TensorType`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Bufferization/IR/BufferizationOps.cpp#L652-L665

Meanwhile, `bufferization.to_buffer` and `bufferization.to_tensor` accept converting between a rank-0 type and an unranked type because `BuiltinTensorExternalModel::verifyCompatibleBufferType` compares `tensorType.getShape() != memrefType.getShape()` without checking `hasRank()`, and both a 0-D ranked type and an unranked type have an empty shape:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Bufferization/IR/BufferizationDialect.cpp#L42-L57

(Even if rank-0 to unranked were rejected by `verifyCompatibleBufferType`, custom `TensorLikeType`/`BufferLikeType` operands allowed on `to_buffer`/`to_tensor` could also fail if not guarded in the two dim canonicalization patterns.)

**Possible fix direction (not tried):**

Guard `DimOfToTensorFolder` so it returns failure unless `memrefToTensorOp.getBuffer().getType()` is a `BaseMemRefType` that is unranked or has rank > 0, and guard `DimOfCastOp` so it returns failure unless `castOp.getOperand().getType()` is a `TensorType` that is unranked or has rank > 0. Additionally, consider checking `tensorType.hasRank() == memrefType.hasRank()` in `BuiltinTensorExternalModel::verifyCompatibleBufferType` if rank-0 <-> unranked conversions are not intended to be valid.

</details>
