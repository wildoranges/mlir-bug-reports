> **Draft note (delete before filing).** F116, mid priority. Not filed. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: valid IR and a fold that runs in every canonicalization. `--one-shot-bufferize` writes the pair of ops that triggers it, from a `tensor.cast` that changes the encoding. In these examples it needs `allow-unknown-ops`, which is off by default, because it does not bufferize `tosa.abs`. The cast is hand-written; no real program with such a cast was found.
> onnx-mlir runs `one-shot-bufferize` with the same two options and then the canonicalizer in its optional Linalg path, and `onnx-mlir-opt` asserts on `bufferize.mlir`. No ONNX model that gives such a cast was found, so do not name it as affected.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][bufferization] ToTensorOp::fold ignores the tensor type: to_tensor(to_buffer(x)) asserts if the encodings differ (--one-shot-bufferize --canonicalize)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`pair.mlir`:
```mlir
func.func @tensor_load_of_buffer_cast(%arg0: tensor<?xf32, 1>) -> tensor<?xf32> {
  %0 = bufferization.to_buffer %arg0 : tensor<?xf32, 1> to memref<?xf32, 1>
  %1 = bufferization.to_tensor %0 : memref<?xf32, 1> to tensor<?xf32>
  return %1 : tensor<?xf32>
}
```

```console
$ mlir-opt pair.mlir --canonicalize
```

`bufferize.mlir`, where `--one-shot-bufferize` writes such a pair:
```mlir
func.func @abs_cast_abs(%arg0: tensor<128xf32, 1>, %i: index) -> f32 {
  %0 = tosa.abs %arg0 : (tensor<128xf32, 1>) -> tensor<128xf32, 1>
  %1 = tensor.cast %0 : tensor<128xf32, 1> to tensor<128xf32>
  %2 = tosa.abs %1 : (tensor<128xf32>) -> tensor<128xf32>
  %3 = tensor.extract %2[%i] : tensor<128xf32>
  return %3 : f32
}
```

```console
$ mlir-opt bufferize.mlir --one-shot-bufferize="bufferize-function-boundaries allow-unknown-ops" --canonicalize
```

The inputs verify. `pair.mlir` is `@tensor_load_of_buffer_cast` of `mlir/test/Dialect/Bufferization/canonicalize.mlir`; I added the encoding and the memory space. `bufferize.mlir` is hand-written. I ran the commands shown here and below on the commit above.

## Expected behaviour

The ops are not folded, or are replaced by a `tensor.cast`. `ToBufferOp::fold`, the opposite fold, compares the types.

## Actual behaviour

```
pair.mlir:3:8: error: 'bufferization.to_tensor' op folder produced a value of incorrect type: 'tensor<?xf32, 1 : i64>', expected: 'tensor<?xf32>'
  %1 = bufferization.to_tensor %0 : memref<?xf32, 1> to tensor<?xf32>
       ^
pair.mlir:3:8: note: see current operation: %1 = "bufferization.to_tensor"(%0) : (memref<?xf32, 1>) -> tensor<?xf32>
mlir-opt: mlir/lib/IR/Operation.cpp:627: void checkFoldResultTypes(Operation *, SmallVectorImpl<OpFoldResult> &): Assertion `false && "incorrect fold result type"' failed.
```

The second command stops at the same assertion:

```
bufferize.mlir:2:8: error: 'bufferization.to_tensor' op folder produced a value of incorrect type: 'tensor<128xf32, 1 : i64>', expected: 'tensor<128xf32>'
```

Without `--canonicalize` it succeeds and gives:

```mlir
    %1 = tosa.abs %0 : (tensor<128xf32, 1 : i64>) -> tensor<128xf32, 1 : i64>
    %2 = bufferization.to_buffer %1 : tensor<128xf32, 1 : i64> to memref<128xf32, strided<[?], offset: ?>>
    %3 = bufferization.to_tensor %2 : memref<128xf32, strided<[?], offset: ?>> to tensor<128xf32>
    %4 = tosa.abs %3 : (tensor<128xf32>) -> tensor<128xf32>
```

`pair.mlir` also asserts with `--sccp` and `--scf-for-loop-canonicalization`, and with a sparse encoding in place of the integer.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ToTensorOp::fold`, `ToTensorOp fold encoding`, `bufferization.to_tensor fold type mismatch`, `to_tensor to_buffer fold sparse encoding`, `checkFoldResultTypes bufferization`, `one-shot-bufferize canonicalize incorrect fold result type` on 2026-12-25; no report of this bug found.
- PR #188188 added the same kind of check to several TOSA folds.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`ToTensorOp::fold` returns the tensor of the `to_buffer` in front of it. It checks the position of the two ops, but not that the tensor types are equal:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Bufferization/IR/BufferizationOps.cpp#L546-L554

`ToBufferOp::fold` compares the types:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Bufferization/IR/BufferizationOps.cpp#L582-L587

The verifiers of both ops compare only the shape and the element type of the tensor and the buffer, so the two tensor types can have different encodings.

`--one-shot-bufferize` writes the pair for a `tensor.cast` that only changes the encoding. Both buffer types are equal, so the cast is a no-op and its buffer is used for the result:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.cpp#L88-L108

**Possible fix direction (hypothesis):**

Fold only if the type of `toBuffer.getTensor()` is the result type. I did not compile this.

</details>
