> **Draft note (delete before filing).** Draft, not filed. F467, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 1: the default `--sparsifier` aborts on a valid program, an upstream test with a static shape in the argument type. Against it: no producer was found. The only upstream code that creates the op keeps the shape and changes the order. The documentation does not say if the shapes may differ, so the answer can be a stricter verifier.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][sparse] The folder of sparse_tensor.reorder_coo returns the input although its type differs from the result type (assertion)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`main.mlir`:
```mlir
#COO = #sparse_tensor.encoding<{map = (d0, d1) -> (d0 : compressed(nonunique), d1 : singleton)}>

func.func @sparse_reorder_coo(%arg0 : tensor<4x8xf32, #COO>) -> tensor<?x?xf32, #COO> {
  %ret = sparse_tensor.reorder_coo quick_sort %arg0 : tensor<4x8xf32, #COO> to tensor<?x?xf32, #COO>
  return %ret : tensor<?x?xf32, #COO>
}
```

Commands:
```console
$ mlir-opt main.mlir --canonicalize
$ mlir-opt main.mlir --sparsifier
```

This is `@sparse_reorder_coo` of `mlir/test/Dialect/SparseTensor/fold.mlir`. I only changed the type of the argument from `tensor<?x?xf32, #COO>` to `tensor<4x8xf32, #COO>`. I ran the commands on the commit above.

## Expected behaviour

The commands do not abort. Or, if the shapes have to be the same, the verifier rejects the op. Today it accepts it. In a control I changed only the encoding of the input, to an unordered COO. Then the op does not fold, and both commands succeed with `tensor<4x8xf32>` and `tensor<?x?xf32>`.

## Actual behaviour

Both commands abort:

```
main.mlir:4:10: error: 'sparse_tensor.reorder_coo' op folder produced a value of incorrect type: 'tensor<4x8xf32, #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : compressed(nonunique), d1 : singleton) }>>', expected: 'tensor<?x?xf32, #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : compressed(nonunique), d1 : singleton) }>>'
Operation.cpp:627: void checkFoldResultTypes(Operation *, SmallVectorImpl<OpFoldResult> &): Assertion `false && "incorrect fold result type"' failed.
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ReorderCOOOp`, `reorder_coo`, `reorder_coo fold`, `sparse_tensor "incorrect fold result type"`, `sparse_tensor canonicalize crash`, `sparse_tensor fold type mismatch` on 2026-12-28; no report of this bug found.
- #247582 (open) is another bug of the same op: its lowering sorts read-only memory in place.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The folder compares only the encodings. The shape is not a part of the encoding:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SparseTensor/IR/SparseTensorDialect.cpp#L2041-L2047

The verifier compares the level maps, the position and coordinate types and the element types, but not the shapes:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SparseTensor/IR/SparseTensorDialect.cpp#L2049-L2065

**Possible fix direction (not tried):**

Return the input only if its type is the type of the result. For equal encodings and different shapes, keep the value and cast it to the result type. It is not enough to leave the op alone: from reading, the lowering without the runtime library asserts that the input is unordered and the result ordered:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SparseTensor/Transforms/SparseTensorCodegen.cpp#L659-L662

Or require the same shape in the verifier.

</details>
