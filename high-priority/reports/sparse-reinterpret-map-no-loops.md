> **Draft note (delete before filing).** Draft, not filed. F470, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 1: the default `--sparsifier` aborts on a valid program, and the same access written with one loop compiles. An upstream pass, `linalg-fold-unit-extent-dims`, writes such an op when only the output without an encoding has a unit dimension. Against it: that pass was put before the sparsifier by hand, and no pipeline that does so was found.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][sparse] sparse-reinterpret-map asserts on a linalg.generic without loops (empty permutation in IterationGraphSorter::topoSort)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`main.mlir`:
```mlir
#DV = #sparse_tensor.encoding<{ map = (d0) -> (d0 : dense) }>

#trait_add_first = {
  indexing_maps = [
    affine_map<() -> (0)>,  // a
    affine_map<() -> ()>    // x (scalar out)
  ],
  iterator_types = [],
  doc = "x += a(0)"
}

func.func @add_first(%arga: tensor<16xf32, #DV>, %argx: tensor<f32>) -> tensor<f32> {
  %0 = linalg.generic #trait_add_first
    ins(%arga: tensor<16xf32, #DV>)
    outs(%argx: tensor<f32>) {
      ^bb(%a: f32, %x: f32):
        %0 = arith.addf %x, %a : f32
        linalg.yield %0 : f32
  } -> tensor<f32>
  return %0 : tensor<f32>
}
```

Commands:
```console
$ mlir-opt main.mlir --sparse-reinterpret-map
$ mlir-opt main.mlir --sparsifier
```

This is `@sum_reduction` of `mlir/test/Dialect/SparseTensor/sparse_1d.mlir` without the loop, with a static size and a dense level. I ran the commands on the commit above. With a compressed level the assertion is the same.

An upstream pass writes such an op. In `one-loop.mlir` below, change every `tensor<4xf32>` to `tensor<1xf32>` (`unit-output.mlir`). This function goes through `--sparsifier`, but this command aborts:

```console
$ mlir-opt unit-output.mlir --linalg-fold-unit-extent-dims --sparsifier
```

because `linalg-fold-unit-extent-dims` removes the loop:

```mlir
#map = affine_map<() -> (0)>
#map1 = affine_map<() -> ()>
...
    %1 = linalg.generic {indexing_maps = [#map, #map1, #map1], iterator_types = []} ins(%arg0, %collapsed : tensor<16xf32, #sparse>, tensor<f32>) outs(%0 : tensor<f32>) {
```

## Expected behaviour

The op is lowered, as it is with one loop. This variant (`one-loop.mlir`) goes through `--sparsifier`:

```mlir
#DV = #sparse_tensor.encoding<{ map = (d0) -> (d0 : dense) }>

func.func @add_first(%arga: tensor<16xf32, #DV>, %argx: tensor<4xf32>) -> tensor<4xf32> {
  %0 = linalg.generic {
      indexing_maps = [affine_map<(i) -> (0)>, affine_map<(i) -> (i)>],
      iterator_types = ["parallel"]}
    ins(%arga: tensor<16xf32, #DV>)
    outs(%argx: tensor<4xf32>) {
      ^bb(%a: f32, %x: f32):
        %0 = arith.addf %x, %a : f32
        linalg.yield %0 : f32
  } -> tensor<4xf32>
  return %0 : tensor<4xf32>
}
```

With a compressed level the pass should leave the op unchanged, as it does with one loop: a constant index into a compressed level is not supported.

## Actual behaviour

All three commands abort:

```
AffineMap.cpp:278: static AffineMap mlir::AffineMap::getPermutationMap(ArrayRef<unsigned int>, MLIRContext *): Assertion `!permutation.empty() && "Cannot create permutation map from empty permutation vector"' failed.
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `IterationGraphSorter`, `IterationGraphSorter topoSort`, `"Cannot create permutation map from empty permutation vector"`, `sparse-reinterpret-map crash`, `sparse_tensor zero loops linalg.generic scalar crash`, `sparsifier linalg.generic no iterators` on 2026-12-28; no report of this bug found.
- #241070 and #231817 have the same assertion for `linalg.transpose` and `vector.transpose` of rank 0. Those are other callers.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`topoSort` takes the order as complete if it has as many entries as there are loops. Without loops the empty order passes this check, and `getPermutationMap` does not take an empty list:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SparseTensor/Transforms/Utils/IterationGraphSorter.cpp#L273-L279

**Possible fix direction (not tried):**

Return an empty map with zero dimensions for zero loops. A null `AffineMap` would mean that there is a cycle. I did not check if the code after it takes such a map.

</details>
