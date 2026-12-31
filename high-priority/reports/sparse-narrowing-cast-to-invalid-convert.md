> **Draft note (delete before filing).** Draft, not filed. F099, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 1: the whole `--sparsifier` pipeline fails on a valid program, and a pass of that pipeline writes the cast that triggers it. Against it: a clean error; the first input is a changed upstream test, the three unmodified ones need `--inline` in front, and no real program was found.
> F099 was on the mid-priority list for another cast at the same line, a dense tensor to a slice encoding, which nothing was found to write; the analysis below names it in one sentence.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][sparse] FuseTensorCast turns a tensor.cast from dynamic to static sizes into an invalid sparse_tensor.convert (--sparsifier rejects a dynamically sized sparse operand next to statically sized dense ones)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`matvec.mlir` is `@matvec` of `mlir/test/Dialect/SparseTensor/sparse_lower.mlir`; I only changed the type of the matrix from `tensor<32x64xf64, #CSR>` to `tensor<?x?xf64, #CSR>`:
```mlir
#CSR = #sparse_tensor.encoding<{map = (d0, d1) -> (d0 : dense, d1 : compressed)}>

#trait_matvec = {
  indexing_maps = [
    affine_map<(i,j) -> (i,j)>,  // A
    affine_map<(i,j) -> (j)>,    // b
    affine_map<(i,j) -> (i)>     // x (out)
  ],
  iterator_types = ["parallel","reduction"],
  doc = "x(i) += A(i,j) * b(j)"
}

func.func @matvec(%arga: tensor<?x?xf64, #CSR>,
             %argb: tensor<64xf64>,
             %argx: tensor<32xf64>) -> tensor<32xf64> {
  %0 = linalg.generic #trait_matvec
      ins(%arga, %argb : tensor<?x?xf64, #CSR>, tensor<64xf64>)
      outs(%argx: tensor<32xf64>) {
    ^bb(%A: f64, %b: f64, %x: f64):
      %0 = arith.mulf %A, %b : f64
      %1 = arith.addf %x, %0 : f64
      linalg.yield %1 : f64
  } -> tensor<32xf64>
  return %0 : tensor<32xf64>
}
```

Command:
```console
$ mlir-opt matvec.mlir --sparsifier
```

Three upstream integration tests fail with the same error, unmodified, if they are inlined first (`--inline` runs `canonicalize` by default, which makes the constant sizes static and writes the cast). They read a `?x?` matrix from a file and multiply it by dense tensors of constant size (`sparse_matvec.mlir`, `sparse_spmm.mlir` and `sparse_sampled_matmul.mlir` in `mlir/test/Integration/Dialect/SparseTensor/CPU`):
```console
$ mlir-opt sparse_matvec.mlir --inline --sparsifier
```

The smallest input for the pass alone is one cast:
```mlir
#CSR = #sparse_tensor.encoding<{map = (d0, d1) -> (d0 : dense, d1 : compressed)}>

func.func @narrowing_cast(%arga: tensor<?x?xf64, #CSR>) -> tensor<32x64xf64, #CSR> {
  %0 = tensor.cast %arga : tensor<?x?xf64, #CSR> to tensor<32x64xf64, #CSR>
  return %0 : tensor<32x64xf64, #CSR>
}
```
```console
$ mlir-opt cast.mlir --pre-sparsification-rewrite
```

## Expected behaviour

The programs compile. `matvec.mlir` goes through `--sparsifier` if all sizes are static, as in the upstream test, and also if all are dynamic.

The cast does no harm if it is left alone. I ran `sparse_matvec.mlir` through `--inline`, lowered the sparse ops by hand without `--pre-sparsification-rewrite` (`--sparse-reinterpret-map --sparsification --sparse-tensor-conversion`), and finished the lowering: it compiles and prints `( 889, 1514, -21, -3431 )`, which is what the test expects.

## Actual behaviour

All three commands fail. The first one prints:
```
matvec.mlir:16:8: error: unexpected conversion mismatch in dimension 0
  %0 = linalg.generic #trait_matvec
       ^
matvec.mlir:16:8: note: see current operation: %0 = "sparse_tensor.convert"(%arg0) : (tensor<?x?xf64, #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>>) -> tensor<32x64xf64, #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>>
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `FuseTensorCast`, `"unexpected conversion mismatch in dimension"`, `pre-sparsification-rewrite tensor.cast`, `sparse_tensor.convert tensor.cast dynamic static`, `sparsifier tensor.cast sparse dynamic`, `InferStaticShapeOfOperands sparse` and `"tensor.cast" "sparse_tensor.convert"` on 2026-12-25; no report of this bug found.
- The pattern was added in 9a018a7b48f0 ([D149489](https://reviews.llvm.org/D149489)).

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`linalg-fuse-elementwise-ops`, the second pass of `--sparsifier`, includes the canonicalization patterns of `linalg.generic`. One of them, `InferStaticShapeOfOperands`, infers the sizes of the matrix from the vectors and casts it. The encoding stays the same:

```mlir
tensor.cast %arg0 : tensor<?x?xf64, #sparse> to tensor<32x64xf64, #sparse>
```

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Linalg/IR/LinalgOps.cpp#L3013-L3022

`FuseTensorCast` in `pre-sparsification-rewrite` then replaces every `tensor.cast` that has a sparse source or result by a `sparse_tensor.convert` with the same types:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/SparseTensor/Transforms/SparseTensorRewriting.cpp#L483-L488

A `sparse_tensor.convert` from a dynamic to a static size is invalid, and the description of the op says so:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/include/mlir/Dialect/SparseTensor/IR/SparseTensorOps.td#L192-L194

The same line also turns a cast from a dense tensor to a slice encoding into an invalid conversion ("cannot convert to a sparse tensor slice").

**Possible fix direction (hypothesis, not compiled):**

Leave the cast alone if both types have the same encoding. Both lowerings already drop such a cast without looking at the sizes:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/SparseTensor/Transforms/SparseTensorConversion.cpp#L349-L364

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/SparseTensor/Transforms/SparseTensorCodegen.cpp#L707-L722

</details>
