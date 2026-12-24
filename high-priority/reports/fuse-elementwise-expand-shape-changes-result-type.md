> **Draft note (delete before filing).** F279, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 1: the complete `--sparsifier` pipeline rejects a valid program, which runs and gives the right values without this rewrite. Against it: the program is hand-written, no real one was found, the failure is an error and not a silent miscompile, and a comment in the source calls the pass "used only for testing" and to be deprecated. But `--sparsifier` and the reference backend of torch-mlir run it. IREE does not set an encoding at that point, so do not name IREE.
> File it together with [F278](../../lower-priority/reports/elementwise-to-linalg-empty-without-encoding.md) and [F280](../../lower-priority/reports/remove-outs-dependency-empty-without-encoding.md) and link them; the causes differ.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][linalg] FoldReshapeWithGenericOpByExpansion replaces tensor.expand_shape by a value of a different type (--sparsifier rejects a valid sparse program)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`sparse.mlir` multiplies two sparse matrices element by element and expands the result to three dimensions:
```mlir
#D2 = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : compressed, d1 : compressed) }>
#D3 = #sparse_tensor.encoding<{ map = (d0, d1, d2) -> (d0 : compressed, d1 : compressed, d2 : compressed) }>
#id = affine_map<(d0, d1) -> (d0, d1)>

func.func @mul_expand(%a: tensor<6x2xf64, #D2>, %b: tensor<6x2xf64, #D2>) -> tensor<2x3x2xf64, #D3> {
  %e = tensor.empty() : tensor<6x2xf64, #D2>
  %m = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%a, %b : tensor<6x2xf64, #D2>, tensor<6x2xf64, #D2>) outs(%e : tensor<6x2xf64, #D2>) {
    ^bb0(%x: f64, %y: f64, %o: f64):
      %p = arith.mulf %x, %y : f64
      linalg.yield %p : f64
  } -> tensor<6x2xf64, #D2>
  %r = tensor.expand_shape %m [[0, 1], [2]] output_shape [2, 3, 2] : tensor<6x2xf64, #D2> into tensor<2x3x2xf64, #D3>
  return %r : tensor<2x3x2xf64, #D3>
}

func.func @main() {
  %da = arith.constant dense<[[1.0, 0.0], [0.0, 2.0], [3.0, 0.0], [0.0, 0.0], [4.0, 5.0], [0.0, 6.0]]> : tensor<6x2xf64>
  %db = arith.constant dense<[[2.0, 1.0], [1.0, 3.0], [4.0, 0.0], [1.0, 1.0], [5.0, 6.0], [7.0, 8.0]]> : tensor<6x2xf64>
  %a = sparse_tensor.convert %da : tensor<6x2xf64> to tensor<6x2xf64, #D2>
  %b = sparse_tensor.convert %db : tensor<6x2xf64> to tensor<6x2xf64, #D2>
  %r = call @mul_expand(%a, %b) : (tensor<6x2xf64, #D2>, tensor<6x2xf64, #D2>) -> tensor<2x3x2xf64, #D3>
  sparse_tensor.print %r : tensor<2x3x2xf64, #D3>
  bufferization.dealloc_tensor %a : tensor<6x2xf64, #D2>
  bufferization.dealloc_tensor %b : tensor<6x2xf64, #D2>
  bufferization.dealloc_tensor %r : tensor<2x3x2xf64, #D3>
  return
}
```

Command:
```console
$ mlir-opt sparse.mlir --sparsifier
```

The function follows `@generic_op_reshape_consumer_static` of `mlir/test/Dialect/Linalg/reshape_fusion.mlir`, with sparse types as in `mlir/test/Dialect/SparseTensor/sparse_reshape.mlir`. I ran the commands shown here and below on the commit above.

## Expected behaviour

The program compiles and prints the six products 2, 6, 12, 20, 30, 48.

## Actual behaviour

```
sparse.mlir:14:3: error: type of return operand 0 ('tensor<2x3x2xf64>') doesn't match function result type ('tensor<2x3x2xf64, #sparse_tensor.encoding<{ map = (d0, d1, d2) -> (d0 : compressed, d1 : compressed, d2 : compressed) }>>') in function @mul_expand
```

The second pass of the pipeline, `linalg-fuse-elementwise-ops`, is enough:

```console
$ mlir-opt sparse.mlir --linalg-fuse-elementwise-ops
```

Without it, sparsification and bufferization accept the program:

```console
$ mlir-opt sparse.mlir --linalg-generalize-named-ops --sparsification-and-bufferization
```

It does not depend on sparse tensors. With the encoding `"foo"` in place of the sparse ones, `--linalg-fuse-elementwise-ops` fails in the same way on this function.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `linalg-fuse-elementwise-ops encoding`, `sparsifier expand_shape`, `getExpandedShapeAndType`, `tensor encoding dropped linalg fusion` on 2026-12-23; no report of this bug found.
- The same omission was fixed in other places: issue #62304 (`tosa-to-linalg` created `tensor.empty` without the encoding) and PR #173720 (`CollapseShapeOp::build`).
- In the discussion of PR #207241 there are different opinions on whether a transformation may drop an encoding. This report is about something else: the IR after the pass is not valid.
- #255129 is the same kind of bug in another rewrite: the canonicalization of `tensor.concat` replaces the op by a value of another type.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`fuseWithReshapeByExpansion` builds the expanded types from the shape and the element type only (`getExpandedShapeAndType`), so the new `linalg.generic` returns `tensor<2x3x2xf64>`. The pattern then replaces the `tensor.expand_shape` by that value, although the op has another result type:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Linalg/Transforms/ElementwiseOpFusion.cpp#L1543-L1556

The comment there compares the replacements with the results of the original `linalg.generic`, not with the result of the `tensor.expand_shape`.

The pass has the comment "Used only for testing" and a TODO to deprecate it. It is nevertheless the second pass of `--sparsifier` (`SparseTensorPipelines.cpp`), and `SparseTensorAttrDefs.td` asks the passes that run before sparsification to be aware of sparse types.

**Possible fix direction:**

Keeping the encoding of the old type is not enough, because the types before and after the expansion have different ones. Either the init operand gets the result type of the `tensor.expand_shape`, or the pattern does not match if the types differ. As a local experiment I did the second and refused results with an encoding. `--sparsifier` then compiles the program, `mlir-runner` prints the six products at the right coordinates, and the tests in `Dialect/{Arith,Linalg,SparseTensor,Tensor,Tosa,XeGPU}` and `Conversion` still pass.

</details>
