> **Draft note (delete before filing).** Draft, not filed. F508, high priority.
> High: `--sparsifier` rejects a valid program, and an upstream pass of that pipeline (`linalg-fuse-elementwise-ops`) writes the form that fails. Against it: the program itself is hand-written; no frontend was found.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][SparseTensor] pre-sparsification-rewrite leaves a sparse value in sparse_tensor.binary regions for a select on a comparison, and sparsification creates invalid IR

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`select.mlir`:
```mlir
#DCSR = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : compressed, d1 : compressed) }>
#sel_trait = {
  indexing_maps = [affine_map<(i,j) -> (i,j)>, affine_map<(i,j) -> (i,j)>, affine_map<(i,j) -> (i,j)>],
  iterator_types = ["parallel", "parallel"]
}
func.func @sparse_select(%arga: tensor<4x4xf64, #DCSR>, %argb: tensor<4x4xf64, #DCSR>) -> tensor<4x4xf64, #DCSR> {
  %xv = tensor.empty() : tensor<4x4xf64, #DCSR>
  %s = arith.constant 2.0 : f64
  %0 = linalg.generic #sel_trait
     ins(%arga, %argb: tensor<4x4xf64, #DCSR>, tensor<4x4xf64, #DCSR>)
      outs(%xv: tensor<4x4xf64, #DCSR>) {
      ^bb(%a: f64, %b: f64, %x: f64):
        %c = arith.cmpf ogt, %a, %s : f64
        %1 = arith.select %c, %a, %b : f64
        linalg.yield %1 : f64
  } -> tensor<4x4xf64, #DCSR>
  return %0 : tensor<4x4xf64, #DCSR>
}
```

Command:
```console
$ mlir-opt select.mlir --sparsification-and-bufferization
```

This is `@sparse_select` of `mlir/test/Dialect/SparseTensor/pre_rewriting.mlir`, with the dense condition input replaced by `%a > 2.0`.

## Expected behaviour

The program compiles. It compiles when the condition is a dense input, a comparison of a dense input, or a value computed outside the `linalg.generic`.

## Actual behaviour

```
error: operand #1 does not dominate this use
```

`--sparsifier` fails in the same way. It also fails when the comparison and the `select` are two `linalg.generic` ops, because `linalg-fuse-elementwise-ops` merges them into the body above. If the comparison reads a third sparse input, `mlir-opt` segfaults.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the high-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/high-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `GenSemiRingSelect`, `sparse_select condition sparse input dominate`, `sparsification "does not dominate this use"`, `pre-sparsification-rewrite select sparse_tensor.binary`, `isValFromDenseInputOrInvariant` on 2026-12-28; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

After `--pre-sparsification-rewrite`, all three regions of the new `sparse_tensor.binary` still contain `arith.cmpf ogt, %in, %cst`, where `%in` is the block argument of the sparse input in the `linalg.generic`. The comparison is cloned before the true and false values are mapped to the region arguments:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SparseTensor/Transforms/SparseTensorRewriting.cpp#L544-L559

The match accepts a comparison when only one of its operands is dense or loop invariant, while the TODO speaks of all leaf values:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SparseTensor/Transforms/SparseTensorRewriting.cpp#L612-L618

**Possible fix direction (not tried):**

Map the true and false values before cloning the comparison, and reject a comparison with any other operand that is neither a dense input nor loop invariant.

</details>
