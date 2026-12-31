> **Draft note (delete before filing).** Draft, not filed. F400, mid priority. Not filed. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `--canonicalize` gives invalid IR for a valid input, but no code was found that slices the result of `linalg.unpack` and changes its encoding. I added the encoding to an upstream test.
> [F388](../../lower-priority/reports/unpack-fold-drops-encoding.md) (lower priority) is the same fold as a separate pattern, with another mistake (it creates a `tensor.empty` without the encoding).
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][linalg] The canonicalization of linalg.unpack replaces the encoding that a tensor.extract_slice declares by that of its source (invalid IR)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`slice.mlir`:
```mlir
#CSF = #sparse_tensor.encoding<{ map = (d0, d1, d2) -> (d0 : dense, d1 : dense, d2 : compressed) }>
func.func @fold_extract_slice_into_unpack_slicing_dim_1(%src : tensor<28x2x1x16x16xf32>, %dest : tensor<28x32x16xf32>) -> tensor<28x17x15xf32, #CSF> {
  %unpack = linalg.unpack %src
      inner_dims_pos = [1, 2]
      inner_tiles = [16, 16]
      into %dest : tensor<28x2x1x16x16xf32> -> tensor<28x32x16xf32>
  %extracted_slice = tensor.extract_slice %unpack
      [0, 0, 0] [28, 17, 15] [1, 1, 1] : tensor<28x32x16xf32> to tensor<28x17x15xf32, #CSF>
  return %extracted_slice : tensor<28x17x15xf32, #CSF>
}
```

Command:
```console
$ mlir-opt slice.mlir --canonicalize
```

This is `@fold_extract_slice_into_unpack_slicing_dim_1` of `mlir/test/Dialect/Linalg/canonicalize.mlir`. I added the encoding to the result of the slice and of the function. I also changed the destination and the result of the unpack from 28x28x15 to 28x32x16, so that the tile size 16 divides these dimensions, as the description of `linalg.unpack` requires. The input verifies. I ran the commands on the commit above.

`tensor.extract_slice` may change the encoding: its verifier does not compare the encodings, and `mlir/test/Integration/Dialect/SparseTensor/CPU/sparse_matmul_slice.mlir` has slices from `#CSR` to `#CSR_SLICE`. If the destination is sparse as well and the slice has the matching slice encoding, as in that test, the command fails in the same way.

## Expected behaviour

The value that replaces the slice has the type of the slice, or the fold is not applied. If the destination and the slice have the same encoding, the fold is right:

```mlir
    %extracted_slice = tensor.extract_slice %arg1[0, 0, 0] [28, 17, 15] [1, 1, 1] : tensor<28x32x16xf32, #sparse> to tensor<28x17x15xf32, #sparse>
    %unpack = linalg.unpack %arg0 inner_dims_pos = [1, 2] inner_tiles = [16, 16] into %extracted_slice : tensor<28x2x1x16x16xf32> -> tensor<28x17x15xf32, #sparse>
    return %unpack : tensor<28x17x15xf32, #sparse>
```

## Actual behaviour

```
slice.mlir:9:3: error: type of return operand 0 ('tensor<28x17x15xf32>') doesn't match function result type ('tensor<28x17x15xf32, #sparse_tensor.encoding<{ map = (d0, d1, d2) -> (d0 : dense, d1 : dense, d2 : compressed) }>>') in function @fold_extract_slice_into_unpack_slicing_dim_1
```

With `--verify-each=false` the pass succeeds. The function then returns a `tensor<28x17x15xf32>` without the encoding.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `UnPackOp canonicalize extract_slice encoding`, `linalg.unpack canonicalize encoding`, `canFoldSliceOp`, `extract_slice unpack canonicalize result type`, `linalg.unpack extract_slice canonicalize invalid IR`, `tensor.extract_slice encoding canonicalize`, `fold extract_slice into linalg.unpack` on 2026-12-25; no report of this bug found.
- PR #133777 (merged) added this fold. PR #181840 (merged) made it reject slices of dimensions that are not tiled.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The fold takes a slice of the destination of the `linalg.unpack`. The type of the new slice is inferred, so it has the encoding of the destination. Then the fold replaces the old slice without a comparison of the types:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Linalg/IR/LinalgOps.cpp#L6699-L6717

`UnPackOp::canFoldSliceOp`, which decides about the fold, looks at the rank, the offsets, the strides and the sizes, but not at the encoding.

**Possible fix direction (not tried):**

Do not fold if the inferred type of the new slice is not the type of the old one.

</details>
