> **Draft note (delete before filing).** Draft, not filed. F469, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 1: the default `--sparsifier` crashes on a valid program, `x += a(i) * 0` with `i32` elements. Its own first pass folds the body to `linalg.yield %out`. Against it: the program was written by hand, and a multiplication by zero is not usual. The same missing check in `isContractionBody` was accepted and fixed (PR #163132).
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][sparse] pre-sparsification-rewrite and sparsification crash on a sparse reduction that yields a block argument (null defining op)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`main.mlir`:
```mlir
#SV = #sparse_tensor.encoding<{ map = (d0) -> (d0 : compressed) }>

#trait_last = {
  indexing_maps = [
    affine_map<(i) -> (i)>,  // a
    affine_map<(i) -> ()>    // x (scalar out)
  ],
  iterator_types = ["reduction"],
  doc = "x = a(i) of the last i"
}

func.func @last(%arga: tensor<?xf32, #SV>, %argx: tensor<f32>) -> tensor<f32> {
  %0 = linalg.generic #trait_last
    ins(%arga: tensor<?xf32, #SV>)
    outs(%argx: tensor<f32>) {
      ^bb(%a: f32, %x: f32):
        linalg.yield %a : f32
  } -> tensor<f32>
  return %0 : tensor<f32>
}
```

Commands:
```console
$ mlir-opt main.mlir --pre-sparsification-rewrite
$ mlir-opt main.mlir --sparse-reinterpret-map --sparsification
$ mlir-opt main.mlir --sparsifier
```

This is `@sum_reduction` of `mlir/test/Dialect/SparseTensor/sparse_1d.mlir`. I removed the addition, yield `%a` and changed the names. I ran the commands on the commit above. `linalg.yield %x` crashes in the same way.

The default pipeline also makes such a reduction itself. `times-zero.mlir`:
```mlir
#SV = #sparse_tensor.encoding<{ map = (d0) -> (d0 : compressed) }>

#trait_sum_reduction = {
  indexing_maps = [
    affine_map<(i) -> (i)>,  // a
    affine_map<(i) -> ()>    // x (scalar out)
  ],
  iterator_types = ["reduction"],
  doc = "x += SUM_i a(i) * 0"
}

func.func @sum_reduction(%arga: tensor<?xi32, #SV>, %argx: tensor<i32>) -> tensor<i32> {
  %c0 = arith.constant 0 : i32
  %0 = linalg.generic #trait_sum_reduction
    ins(%arga: tensor<?xi32, #SV>)
    outs(%argx: tensor<i32>) {
      ^bb(%a: i32, %x: i32):
        %0 = arith.muli %a, %c0 : i32
        %1 = arith.addi %x, %0 : i32
        linalg.yield %1 : i32
  } -> tensor<i32>
  return %0 : tensor<i32>
}
```

```console
$ mlir-opt times-zero.mlir --sparsifier
```

The first pass of the pipeline, `linalg-generalize-named-ops`, folds the body (seen with `--mlir-print-ir-after=linalg-generalize-named-ops`):

```mlir
  ^bb0(%in: i32, %out: i32):
    linalg.yield %out : i32
```

`pre-sparsification-rewrite` then crashes on it.

## Expected behaviour

No crash. If the reduction is not supported, `sparsification` can leave the `linalg.generic` in place, as `rejected.mlir` tests it for other reductions, and the whole pipeline can report an error.

## Actual behaviour

All commands crash with a segmentation fault (exit code 139). `--pre-sparsification-rewrite` and `--sparsifier`:

```
#4 mlir::Operation::getName() mlir/include/mlir/IR/Operation.h:115:36
#5 mlir::Operation::getRegisteredInfo() mlir/include/mlir/IR/Operation.h:120:12
...
#8 (anonymous namespace)::GenSemiRingReduction::matchAndRewrite(mlir::linalg::GenericOp, mlir::PatternRewriter&) const mlir/lib/Dialect/SparseTensor/Transforms/SparseTensorRewriting.cpp:660:10
```

`--sparse-reinterpret-map --sparsification` crashes in another place, `GenericOpSparsifier::matchAndRewrite` (`Sparsification.cpp:1455`).

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `GenSemiRingReduction`, `GenericOpSparsifier`, `SparseTensorRewriting.cpp crash`, `sparse reduction yield crash`, `linalg.generic yield block argument sparsifier`, `pre-sparsification-rewrite linalg.yield block argument crash` on 2026-12-28; no report of this bug found.
- PR #163132 (merged) fixed the same mistake in `isContractionBody`, for a dense reduction that yields `%out`.
- #251107 (open) is a crash for a `sparse_tensor.foreach` that yields a block argument. It is in another pattern, and PR #251290 for it does not touch these two places.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

Both patterns take the defining op of the yielded value and give it to `isa`. A block argument has no defining op, so the pointer is null:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SparseTensor/Transforms/SparseTensorRewriting.cpp#L656-L663

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SparseTensor/Transforms/Sparsification.cpp#L1451-L1455

**Possible fix direction (not tried):**

Use `isa_and_nonnull` in the first place, and return failure for a null `redop` in the second.

</details>
