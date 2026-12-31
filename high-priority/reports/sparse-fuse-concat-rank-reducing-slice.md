> **Draft note (delete before filing).** Draft, not filed. F468, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 1: `--sparsifier` fails on a valid, ordinary program, a dense one. An upstream pass, `linalg-fold-unit-extent-dims`, writes the rank-reducing slice. Against it: that pass was put before the sparsifier by hand, and no pipeline that does so was found. torch-mlir lowers `torch.cat` and `torch.select` to a slice that keeps its rank, which works, so do not name it as affected.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][sparse] pre-sparsification-rewrite asserts on a rank-reducing tensor.extract_slice of a tensor.concat (--sparsifier crashes on a dense program)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`dense.mlir`:
```mlir
func.func @concat_slice(%a: tensor<8x4xf32>, %b: tensor<8x4xf32>) -> tensor<8xf32> {
  %0 = tensor.concat dim(1) %a, %b : (tensor<8x4xf32>, tensor<8x4xf32>) -> tensor<8x8xf32>
  %1 = tensor.extract_slice %0[0, 4] [8, 1] [1, 1] : tensor<8x8xf32> to tensor<8xf32>
  return %1 : tensor<8xf32>
}
```

Commands:
```console
$ mlir-opt dense.mlir --pre-sparsification-rewrite
$ mlir-opt dense.mlir --sparsifier
```

I ran the commands on the commit above. The test of this rewrite, `mlir/test/Dialect/SparseTensor/fuse_sparse_concat_with_extract_slice.mlir`, asserts in the same way if the result type of its third slice is changed to the rank-reduced `tensor<128x32x32xf32>` (without the encoding), also in the result types of the function and in `return`.

An upstream pass writes such a slice. With `tensor<8x1xf32>` as the result of the slice and of the function (`unit-column.mlir`), both commands succeed, and this one aborts:

```console
$ mlir-opt unit-column.mlir --linalg-fold-unit-extent-dims --sparsifier
```

because `linalg-fold-unit-extent-dims` makes the slice rank-reducing:

```mlir
    %extracted_slice = tensor.extract_slice %concat[0, 4] [8, 1] [1, 1] : tensor<8x8xf32> to tensor<8xf32>
    %expanded = tensor.expand_shape %extracted_slice [[0, 1]] output_shape [8, 1] : tensor<8xf32> into tensor<8x1xf32>
```

## Expected behaviour

The slice does not cover one of the inputs of the concatenation, so the rewrite should leave it alone, as it does for the slice of type `tensor<8x1xf32>`.

## Actual behaviour

Both commands on `dense.mlir` and the last command on `unit-column.mlir` abort:

```
SmallVector.h:309: reference llvm::SmallVectorTemplateCommon<mlir::OpFoldResult>::operator[](size_type) [T = mlir::OpFoldResult]: Assertion `idx < size()' failed.
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `FuseExtractSliceWithConcat`, `pre-sparsification-rewrite`, `pre-sparsification-rewrite extract_slice`, `sparse tensor.concat extract_slice crash`, `tensor.concat tensor.extract_slice rank-reducing crash`, `sparsifier rank-reducing extract_slice` on 2026-12-28; no report of this bug found.
- PR #89825 added the rewrite.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`FuseExtractSliceWithConcat` takes the rank from the result of the slice and allocates `srcStrides` and `srcOffsets` with it:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SparseTensor/Transforms/SparseTensorRewriting.cpp#L231-L236

It then writes `srcOffsets[dim]`, where `dim` is the dimension of the concatenation and counts in the full rank:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SparseTensor/Transforms/SparseTensorRewriting.cpp#L264-L268

For a slice that drops a dimension, `dim` can be equal to or larger than the length. The rewrite does not ask if an operand is sparse, so dense programs are affected too.

**Possible fix direction (not tried):**

Take the rank from the source of the slice. The type of the operand is compared with the type of the result before the replacement, so a rank-reducing slice would then be left alone.

</details>
