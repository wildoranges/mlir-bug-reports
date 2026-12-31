> **Draft note (delete before filing).** Draft, not filed. F459, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 1: `iree-compile` rejects a valid program because of this pattern, which is in its default pipeline, and compiles the same computation when the operand is an input instead of the init. Against it: I wrote this program after an end-to-end test of IREE, nothing was found that creates such an op, and the failure is an error and not a silent miscompile. Without condition 1 it would be on the mid-priority list.
> The open PR #195912 changes the same pattern; look at it again before filing.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][linalg] linalg-fold-unit-extent-dims drops the encoding of an init operand that it moves to the inputs (invalid IR; iree-compile rejects a valid program)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux
- IREE run: `d7527a5cff72` (assertions on); its bundled llvm-project has the same code in this pattern

## Reproducer

An unmodified upstream test, which does not run this pass itself:
```console
$ mlir-opt mlir/test/Dialect/SparseTensor/one_trip.mlir --linalg-fold-unit-extent-dims
```

Its function is:
```mlir
#Dense = #sparse_tensor.encoding<{
  map = (d0, d1) -> (d0 : dense, d1 : dense)
}>

#trait_scale = {
  indexing_maps = [
    affine_map<(i,j) -> (i,j)>  // X (out)
  ],
  iterator_types = ["parallel", "parallel"],
  doc = "X(i,j) = X(i,j) * 2.0"
}

func.func @sparse_scale(%argx: tensor<1x1xf32, #Dense>) -> tensor<1x1xf32, #Dense> {
  %c = arith.constant 2.0 : f32
  %0 = linalg.generic #trait_scale
    outs(%argx: tensor<1x1xf32, #Dense>) {
      ^bb(%x: f32):
        %1 = arith.mulf %x, %c : f32
        linalg.yield %1 : f32
  } -> tensor<1x1xf32, #Dense>
  return %0 : tensor<1x1xf32, #Dense>
}
```

The same with an encoding of IREE. `in-place.mlir` is `@i1_type` of `tests/e2e/subbyte_types/subbyte_types.mlir`; I made `%rhs` the init in place of the `tensor.empty`, removed the indexing map and the block argument that were left over, and the XOR reads the init. It computes the same value:
```mlir
func.func @i1_type_in_place() {
  %c0 = arith.constant 0 : index
  %c255 = arith.constant 255 : i8
  %input1 = util.unfoldable_constant dense<[85]> : tensor<1xi8>  // b01010101
  %input2 = util.unfoldable_constant dense<[170]> : tensor<1xi8> // b10101010
  %lhs = flow.tensor.bitcast %input1 : tensor<1xi8> -> tensor<8xi1, #iree_encoding.packed_storage>
  %rhs = flow.tensor.bitcast %input2 : tensor<1xi8> -> tensor<8xi1, #iree_encoding.packed_storage>
  %res = linalg.generic
        {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]}
        ins(%lhs : tensor<8xi1, #iree_encoding.packed_storage>) outs(%rhs: tensor<8xi1, #iree_encoding.packed_storage>) {
  ^bb0(%inlhs: i1, %out: i1):
    %inres = arith.xori %inlhs, %out: i1
    linalg.yield %inres : i1
  } -> tensor<8xi1, #iree_encoding.packed_storage>
  %tensor_res = flow.tensor.bitcast %res : tensor<8xi1, #iree_encoding.packed_storage> -> tensor<1xi8>
  check.expect_eq_const(%tensor_res, dense<[255]> : tensor<1xi8>) : tensor<1xi8>
  return
}
```

```console
$ iree-compile in-place.mlir --iree-hal-target-backends=llvm-cpu -o /dev/null
```

## Expected behaviour

The new init operand keeps the encoding, so the result is valid IR. For `in-place.mlir` that is exactly the unmodified `@i1_type`: both operands are inputs, and the init is a `tensor.empty` of the encoded type. `iree-compile` compiles `@i1_type`.

Without the encoding, `one_trip.mlir` gives valid IR with this pass.

## Actual behaviour

The pass succeeds, and the verifier refuses what it wrote:
```
one_trip.mlir:27:8: error: 'linalg.generic' op expected type of operand #1 ('tensor<1x1xf32>') to match type of corresponding result ('tensor<1x1xf32, #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : dense) }>>')
  %0 = linalg.generic #trait_scale
       ^
```

`iree-compile` stops in `iree-dispatch-creation-fold-unit-extent-dims`, which uses the same pattern:
```
in-place.mlir:8:10: error: 'linalg.generic' op expected type of operand #2 ('tensor<8xi1>') to match type of corresponding result ('tensor<8xi1, #iree_encoding.packed_storage>')
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `MoveInitOperandsToInput`, `MoveInitOperandsToInput encoding`, `linalg-fold-unit-extent-dims encoding`, `linalg-fold-unit-extent-dims crash`, `linalg-fold-unit-extent-dims sparse_tensor invalid`, `DropUnitDims encoding tensor.empty` on 2026-12-28; no report of this bug found.
- PR #195912 (open) changes this pattern, but does not fix this bug, from reading the patch on 2026-12-28. It leaves an init where it is only if the init comes from a `tensor.extract_slice` and the result goes to a `tensor.insert_slice`, which neither example has. The new `tensor.empty` is still created without the encoding.
- Issue #62304 (fixed) was the same omission in `tosa-to-linalg`: `tensor.empty` created without the encoding.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`MoveInitOperandsToInput` creates the new init from the sizes and the element type of the old one. The result type of the new `linalg.generic` still has the encoding:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Linalg/Transforms/DropUnitDims.cpp#L118-L133

Other rewrites in this file look at the encoding and decline, for example:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Linalg/Transforms/DropUnitDims.cpp#L308-L313

**Possible fix direction (not tried):**

Pass the encoding of the old init type to `tensor::EmptyOp::create`; the builder has a parameter for it:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/Tensor/IR/TensorOps.td#L315-L316

</details>
