> Draft, not filed. I do not plan to file it unless someone asks. F458.
> Lower because the input mixes a tensor and a memref in one op. Linalg does not allow that for its structured ops, for `linalg.pack` and for `linalg.unpack`; for `linalg.softmax` nothing says so and the verifier accepts it. Nothing was found that creates such an op.

# [fuzzer-found][mlir][linalg] one-shot-bufferize asserts on a linalg.softmax with one tensor and one memref operand

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`softmax.mlir`:
```mlir
func.func @bufferize_softmax(%arg0: tensor<2x16x32xf32>, %arg1: memref<2x16x32xf32>) {
  linalg.softmax dimension(2)
      ins(%arg0 : tensor<2x16x32xf32>)
      outs(%arg1: memref<2x16x32xf32>)
  return
}
```

Command:
```console
$ mlir-opt softmax.mlir --one-shot-bufferize
```

This is `@bufferize_softmax` of `mlir/test/Dialect/Linalg/bufferize.mlir` with a memref as the output. With a memref as the input and a tensor as the output the assertion is the same.

## Expected behaviour

An error. If the op may not mix tensors and memrefs, the verifier should say so, as it does for `linalg.copy`:

```
error: 'linalg.copy' op expected to have pure tensor or buffer semantics
```

If it may, the bufferization should report that it does not support it, as the code for `linalg.pack` does ("mixed tensor/buffer semantic op not supported yet").

## Actual behaviour

```
mlir-opt: mlir/lib/Dialect/Bufferization/IR/BufferizableOpInterface.cpp:767: FailureOr<Value> mlir::bufferization::getBuffer(RewriterBase &, Value, const BufferizationOptions &, const BufferizationState &): Assertion `llvm::isa<TensorLikeType>(value.getType()) && "unexpected non-tensor type"' failed.
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `SoftmaxOpInterface`, `linalg.softmax bufferize`, `linalg.softmax crash`, `linalg.softmax mixed tensor memref`, `"unexpected non-tensor type"` on 2026-12-28; no report of this bug found.
- PR #80660 disallowed mixed operands for structured ops (`LinalgOp`). `linalg.softmax` is not one of them. PR #97019 added its bufferization later.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`SoftmaxOpInterface::bufferize` calls `getBuffer` on both operands without asking whether they are tensors:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Linalg/Transforms/BufferizableOpInterfaceImpl.cpp#L178-L195

The implementation for `linalg.pack` right below checks first:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Linalg/Transforms/BufferizableOpInterfaceImpl.cpp#L207-L214

The verifier of the op compares only shapes and the dimension:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Linalg/IR/LinalgOps.cpp#L3101-L3116

**Possible fix direction (not tried):**

Reject mixed operands in `SoftmaxOp::verify`, or return an error in `SoftmaxOpInterface::bufferize` as for `linalg.pack`.

</details>
