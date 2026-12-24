> Draft, not filed. I do not plan to file it unless someone asks. F280.
> Lower: I put the encoding into an upstream test, the pass is marked as used only for testing, sparse encodings are skipped on purpose, and nothing was found that produces such an input. IREE runs the same patterns in this order but does not set an encoding there, so do not name IREE.
> File it together with [F278](elementwise-to-linalg-empty-without-encoding.md) and [F279](../../high-priority/reports/fuse-elementwise-expand-shape-changes-result-type.md) and link them; the causes differ.

# [fuzzer-found][mlir][linalg] RemoveOutsDependency creates tensor.empty without the encoding (linalg-fuse-elementwise-ops gives an invalid linalg.generic)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`addf.mlir`:
```mlir
func.func @addf_rank1(%arg0: tensor<?xf32, "foo">, %arg1: tensor<?xf32, "foo">) -> tensor<?xf32, "foo"> {
  %0 = arith.addf %arg0, %arg1 : tensor<?xf32, "foo">
  return %0 : tensor<?xf32, "foo">
}
```

Command:
```console
$ mlir-opt addf.mlir --convert-elementwise-to-linalg --linalg-fuse-elementwise-ops
```

This is `@addf_rank1` of `mlir/test/Dialect/Linalg/convert-elementwise-to-linalg.mlir` with the encoding `"foo"` added to the types. I ran the command on the commit above.

## Expected behaviour

Valid IR, as without the encoding.

## Actual behaviour

```
addf.mlir:2:8: error: 'linalg.generic' op expected type of operand #2 ('tensor<?xf32>') to match type of corresponding result ('tensor<?xf32, "foo">')
```

The first pass gives valid IR. It uses `%arg0` as the init operand, and the body does not read it. The second pass then replaces that operand by a `tensor.empty` of another type.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `RemoveOutsDependency`, `linalg-fuse-elementwise-ops encoding` on 2026-12-23; no report of this bug found.
- The same omission was fixed in other places: issue #62304 (`tosa-to-linalg` created `tensor.empty` without the encoding) and PR #173720 (`CollapseShapeOp::build`).
- In the discussion of PR #207241 there are different opinions on whether a transformation may drop an encoding. This report is about something else: the IR after the pass is not valid.
- #73745 (open) asks that `RemoveOutsDependency` keep the destination. A change in that direction might fix this as well.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`RemoveOutsDependency` creates the `tensor.empty` from the sizes and the element type:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Linalg/Transforms/ElementwiseOpFusion.cpp#L2668-L2690

It skips sparse tensors ("If outs is sparse, leave it to the sparsifier"), so only other encodings are affected.

**Possible fix direction:**

Pass the encoding of the operand type to `tensor.empty`. As a local experiment I did that. The result is then valid, and the tests in `Dialect/{Arith,Linalg,SparseTensor,Tensor,Tosa,XeGPU}` and `Conversion` still pass.

</details>
