> Draft, not filed. I do not plan to file it unless someone asks. F388.
> Lower because nothing was found that puts an encoding on the result of `linalg.unpack`: I added it to upstream tests. The two patterns are only in a test pass and in a transform op upstream. IREE has them in passes of its own, but nothing was found there that writes such an op, so do not name IREE.
> [F400](../../mid-priority/reports/unpack-canonicalize-slice-encoding.md) (mid priority) is the same fold in the canonicalization of `linalg.unpack`, with another mistake: it replaces the encoding that the slice declares.

# [fuzzer-found][mlir][linalg] Folding tensor.extract_slice or linalg.transpose into linalg.unpack drops the encoding of the result type (invalid IR)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`slice.mlir`:
```mlir
#CSF = #sparse_tensor.encoding<{ map = (d0, d1, d2) -> (d0 : dense, d1 : dense, d2 : compressed) }>
func.func @fold_extract_slice_into_unpack_slicing_dim_1(%src : tensor<28x2x1x16x16xf32>, %dest : tensor<28x32x16xf32, #CSF>) -> tensor<28x17x15xf32, #CSF> {
  %unpack = linalg.unpack %src
      inner_dims_pos = [1, 2]
      inner_tiles = [16, 16]
      into %dest : tensor<28x2x1x16x16xf32> -> tensor<28x32x16xf32, #CSF>
  %extracted_slice = tensor.extract_slice %unpack
      [0, 0, 0] [28, 17, 15] [1, 1, 1] : tensor<28x32x16xf32, #CSF> to tensor<28x17x15xf32, #CSF>
  return %extracted_slice : tensor<28x17x15xf32, #CSF>
}
```

`transpose.mlir`:
```mlir
#CSR = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>
func.func @linalg_transpose_linalg.unpack_fold(%arg0: tensor<1x1x4x16xi32>) -> tensor<16x4xi32, #CSR> {
  %0 = tensor.empty() : tensor<1x1x16x4xi32>
  %transposed = linalg.transpose ins(%arg0 : tensor<1x1x4x16xi32>)
                outs(%0 : tensor<1x1x16x4xi32>)
                permutation = [1, 0, 3, 2]
  %1 = tensor.empty() : tensor<16x4xi32, #CSR>
  %unpack = linalg.unpack %transposed
            outer_dims_perm = [0, 1]
            inner_dims_pos = [0, 1]
            inner_tiles = [16, 4] into
            %1 : tensor<1x1x16x4xi32> -> tensor<16x4xi32, #CSR>
  return %unpack : tensor<16x4xi32, #CSR>
}
```

Commands:
```console
$ mlir-opt slice.mlir --test-linalg-transform-patterns=test-fold-into-pack-and-unpack
$ mlir-opt transpose.mlir --test-linalg-transform-patterns=test-fold-into-pack-and-unpack
```

The inputs verify. They are `@fold_extract_slice_into_unpack_slicing_dim_1` of `mlir/test/Dialect/Linalg/canonicalize.mlir` and `@linalg_transpose_linalg.unpack_fold` of `mlir/test/Dialect/Tensor/fold-into-pack-and-unpack.mlir`; I added the encoding. For `slice.mlir` I also changed the destination and the result of the unpack from 28x28x15 to 28x32x16, so that the tile size 16 divides these dimensions, as the description of `linalg.unpack` requires. I ran the commands shown here and below on the commit above.

## Expected behaviour

The new `linalg.unpack` has the type of the op that it replaces, or the pattern does not match. `--canonicalize` has the same fold, and on `slice.mlir` it keeps the encoding:

```mlir
    %extracted_slice = tensor.extract_slice %arg1[0, 0, 0] [28, 17, 15] [1, 1, 1] : tensor<28x32x16xf32, #sparse> to tensor<28x17x15xf32, #sparse>
    %unpack = linalg.unpack %arg0 inner_dims_pos = [1, 2] inner_tiles = [16, 16] into %extracted_slice : tensor<28x2x1x16x16xf32> -> tensor<28x17x15xf32, #sparse>
    return %unpack : tensor<28x17x15xf32, #sparse>
```

## Actual behaviour

```
slice.mlir:9:3: error: type of return operand 0 ('tensor<28x17x15xf32>') doesn't match function result type ('tensor<28x17x15xf32, #sparse_tensor.encoding<{ map = (d0, d1, d2) -> (d0 : dense, d1 : dense, d2 : compressed) }>>') in function @fold_extract_slice_into_unpack_slicing_dim_1
transpose.mlir:13:3: error: type of return operand 0 ('tensor<16x4xi32>') doesn't match function result type ('tensor<16x4xi32, #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>>') in function @linalg_transpose_linalg.unpack_fold
```

With `--verify-each=false` the first command succeeds and leaves this IR behind:

```mlir
    %0 = "tensor.empty"() : () -> tensor<28x17x15xf32>
    %1 = "linalg.unpack"(%arg0, %0) <{inner_dims_pos = array<i64: 1, 2>, static_inner_tiles = array<i64: 16, 16>}> : (tensor<28x2x1x16x16xf32>, tensor<28x17x15xf32>) -> tensor<28x17x15xf32>
    "func.return"(%1) : (tensor<28x17x15xf32>) -> ()
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `FoldUnpackWithExtractSliceOp`, `FoldConsumerUnPackWithProducerLinalgTransposeOp`, `linalg.unpack extract_slice encoding`, `linalg.unpack transpose encoding`, `fold linalg.unpack tensor.extract_slice`, `linalg pack unpack encoding attribute dropped` on 2026-12-25; no report of this bug found.
- The same omission was fixed in other places: PR #176427 (folding into `tensor.empty`), issue #62304 (`tosa-to-linalg`).
- In the discussion of PR #207241 there are different opinions on whether a transformation may drop an encoding. This report is about something else: the IR after the pass is not valid.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

Both patterns create the destination of the new op with `tensor::EmptyOp::create` from the sizes and the element type. The result type of `linalg.unpack` is the type of its destination, so the value that replaces the old op has no encoding:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Linalg/Transforms/PackAndUnpackPatterns.cpp#L343-L349

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Linalg/Transforms/PackAndUnpackPatterns.cpp#L631-L638

The two folds into `linalg.pack` in the same file fail in the same way when the replaced op has an encoding: `PackOp::createDestinationTensor` does not take one. `FoldProducerUnPackWithConsumerLinalgTransposeOp` reuses the destination of the `linalg.transpose` and is right.

**Possible fix direction (hypothesis):**

Pass the encoding of the replaced result type to `tensor.empty`. I did not compile this.

</details>
