> **Draft note (delete before filing).** Draft, not filed. F374, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 1: the whole `--sparsifier` pipeline fails on a conversion that the description of the op shows as an example. Against it: a clean error; the inputs are changed upstream tests, and no real program was found.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][sparse] FoldConvertIntoProducer gives the producer the type of the sparse_tensor.convert also when the sizes or the element type change (invalid IR; --sparsifier fails on a valid program)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`static-to-dynamic.mlir` is `@fold_convert` of `mlir/test/Dialect/SparseTensor/fuse_sparse_convert_into_producer.mlir`; I only changed the result type of the conversion from `tensor<128x32x32x1xf32, #CCCD>` to `tensor<?x?x?x?xf32, #CCCD>`:
```mlir
#trait = {
  indexing_maps = [
      affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
      affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
      affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
      affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
  ],
  iterator_types = ["parallel", "parallel", "parallel", "parallel"]
}
#CCCD = #sparse_tensor.encoding<{ map = (d0, d1, d2, d3) -> (d0 : compressed, d1 : compressed, d2 : compressed, d3 : dense) }>
func.func @fold_convert(%arg0: tensor<128x32x32x1xf32>, %arg1: tensor<128x32x32x1xf32>, %arg2: tensor<128x32x32x1xf32>) -> tensor<?x?x?x?xf32, #CCCD> {
  %cst = arith.constant 0.000000e+00 : f32
  %cst_0 = arith.constant 1.000000e+00 : f32
  %cst_1 = arith.constant 1.000000e+00 : f32
  %0 = tensor.empty() : tensor<128x32x32x1xf32>
  %1 = linalg.generic #trait
  ins(%arg0, %arg1, %arg2 : tensor<128x32x32x1xf32>, tensor<128x32x32x1xf32>, tensor<128x32x32x1xf32>)
  outs(%0 : tensor<128x32x32x1xf32>) {
    ^bb0(%in: f32, %in_2: f32, %in_3: f32, %out: f32):
      %3 = arith.subf %cst_0, %in_2 : f32
      %4 = arith.mulf %in, %3 : f32
      %5 = arith.mulf %4, %cst_1 : f32
      %6 = arith.addf %5, %in_3 : f32
      %7 = arith.subf %6, %cst_0 : f32
      %8 = arith.cmpf uge, %7, %cst : f32
      %9 = arith.uitofp %8 : i1 to f32
      linalg.yield %9 : f32
    } -> tensor<128x32x32x1xf32>
  %2 = sparse_tensor.convert %1 : tensor<128x32x32x1xf32> to tensor<?x?x?x?xf32, #CCCD>
  return %2 : tensor<?x?x?x?xf32, #CCCD>
}
```

Commands:
```console
$ mlir-opt static-to-dynamic.mlir --pre-sparsification-rewrite
$ mlir-opt static-to-dynamic.mlir --sparsifier
```

The description of `sparse_tensor.convert` allows this: the sizes may "relax from a static to a dynamic size", and one of its examples converts `tensor<32x32xf32>` to `tensor<?x?xf32, #CSR>`.

`f32-to-f64.mlir` is the same function with the result type `tensor<128x32x32x1xf64, #CCCD>`. The description does not mention the element type; the verifier accepts the change.

## Expected behaviour

The conversion is folded only if it changes nothing but the encoding. If the function also returns the dense `%1`, so that `%1` has two uses and the pattern does not apply, `static-to-dynamic.mlir` goes through `--sparsifier`.

## Actual behaviour

Both commands fail:
```
static-to-dynamic.mlir:15:8: error: 'tensor.empty' op incorrect number of dynamic sizes, has 0, expected 4
  %0 = tensor.empty() : tensor<128x32x32x1xf32>
       ^
static-to-dynamic.mlir:15:8: note: see current operation: %2 = "tensor.empty"() : () -> tensor<?x?x?x?xf32, #sparse_tensor.encoding<{ map = (d0, d1, d2, d3) -> (d0 : compressed, d1 : compressed, d2 : compressed, d3 : dense) }>>
```

`f32-to-f64.mlir` fails with both commands as well:
```
f32-to-f64.mlir:27:7: error: 'linalg.yield' op type of yield operand 1 ('f32') doesn't match the element type of the enclosing linalg.generic op ('f64')
```

Without the fold, that one still does not get through `--sparsifier`: a later pass then writes a `tensor.insert` whose scalar has the wrong type. That looks like a separate problem.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `FoldConvertIntoProducer`, `sparse_tensor.convert dynamic tensor.empty`, `sparse_tensor.convert element type producer`, `sparse_tensor.convert fold producer crash`, `pre-sparsification-rewrite convert` and `sparse_tensor.convert invalid IR` on 2026-12-25; no report of this bug found.
- #252055 (open) is about the same pattern, but another problem: explicit zeros are stored when the producer has sparse inputs.
- The pattern was added in PR #89999.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`FoldConvertIntoProducer` checks the producer, but does not compare the two types of the conversion. It sets the result type of the conversion on a clone of the `tensor.empty`, which keeps its operands, and on the `linalg.generic`, which keeps its region:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/SparseTensor/Transforms/SparseTensorRewriting.cpp#L288-L316

**Possible fix direction (hypothesis, not compiled):**

Return failure unless `tensor::isSameTypeWithoutEncoding` holds for the source and the result type of the conversion. `FuseTensorCast` in the same file uses that check:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/SparseTensor/Transforms/SparseTensorRewriting.cpp#L471-L481

</details>
