> **Draft, not filed.** F394, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 1: a complete real pipeline (`--sparsifier`) fails on a valid program.
> Against it: no real program was found; the encoding was added to upstream tests. The pipeline of torch-mlir crashes on two transposes in a row (canonicalization composes them into an identity), but only when the result of the first one is typed as dense. I wrote those types by hand and did not run the importer; with hand-written types CSR, CSC, CSR nothing crashes. So do not name torch-mlir as a producer.

# [fuzzer-found][mlir][linalg] The folder of an identity linalg.transpose returns the input although its type differs from the result type (assertion for a sparse input and a dense result)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`transpose.mlir`:
```mlir
#CSF = #sparse_tensor.encoding<{ map = (d0, d1, d2) -> (d0 : dense, d1 : dense, d2 : compressed) }>
func.func @transpose_identity_perm(%input: tensor<16x32x64xf32, #CSF>,
                                   %init: tensor<16x32x64xf32>) -> tensor<16x32x64xf32> {
  %transpose = linalg.transpose
      ins(%input:tensor<16x32x64xf32, #CSF>)
      outs(%init:tensor<16x32x64xf32>)
      permutation = [0, 1, 2]
  func.return %transpose : tensor<16x32x64xf32>
}
```

Commands (both crash):
```console
$ mlir-opt transpose.mlir --canonicalize
$ mlir-opt transpose.mlir --sparsifier
```

The input verifies: the permutation, the sizes and the element types fit, and the result has the type of the init. It is `@transpose_identity_perm` of `mlir/test/Dialect/Linalg/canonicalize.mlir`; I only added the encoding to `%input`. I ran the commands on the commit above.

## Expected behaviour

The op converts a sparse tensor into a dense one, so it must not fold to its input. The same copy written as a `linalg.generic` is canonicalized to a conversion:

```mlir
    %0 = sparse_tensor.convert %arg0 : tensor<16x32x64xf32, #sparse> to tensor<16x32x64xf32>
```

and `--sparsifier` compiles that version. It also compiles the `linalg.transpose` if the permutation is `[1, 0, 2]` and the init and the result are `tensor<32x16x64xf32>`.

## Actual behaviour

```
transpose.mlir:4:16: error: 'linalg.transpose' op folder produced a value of incorrect type: 'tensor<16x32x64xf32, #sparse_tensor.encoding<{ map = (d0, d1, d2) -> (d0 : dense, d1 : dense, d2 : compressed) }>>', expected: 'tensor<16x32x64xf32>'
mlir-opt: mlir/lib/IR/Operation.cpp:627: void checkFoldResultTypes(Operation *, SmallVectorImpl<OpFoldResult> &): Assertion `false && "incorrect fold result type"' failed.
```

Two other upstream tests of the same file crash in `--canonicalize` if `%input` has a sparse encoding and nothing else is changed:

- `@transpose_transpose_cancel`: the two transposes are merged into an identity.
- `@broadcast_transpose_fold_2dim`: the pattern that swaps the two ops creates a transpose of a 1-D tensor, which is always an identity, with a dense result.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `linalg.transpose fold encoding`, `TransposeOp::fold linalg`, `linalg.transpose identity permutation sparse`, `"incorrect fold result type" linalg`, `linalg.transpose canonicalize crash`, `SwapTransposeWithBroadcast` on 2026-12-25; no report of this bug found.
- PR #102888 (merged) fixed another bug of the same folder.
- #241070 (open) is about a rank-0 `linalg.transpose`: the verifier asserts.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The folder returns the input for an identity permutation and does not compare the types:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Linalg/IR/LinalgOps.cpp#L2348-L2352

The verifier checks the permutation, the permuted sizes and the element types, and that the result has the type of the init. It does not compare the encodings of the input and the init, so they may differ.

`EraseIdentityLinalgOp` in the same file, which is used for `linalg.generic` and `linalg.broadcast`, compares the types and creates a `sparse_tensor.convert` or a `tensor.cast` if they differ:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Linalg/IR/LinalgOps.cpp#L1459-L1476

**Possible fix direction:**

Do not fold if the type of the input is not the type of the result. I have not tried it.

</details>
