> **Draft note (delete before filing).** Draft, not filed. F502, high priority.
> High: `--sparsifier` asserts on a valid program, and upstream passes write such an op. Against it: those passes were put before the sparsification by hand; no frontend or real program was found.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][sparse] pre-sparsification-rewrite asserts on a linalg.generic whose arith.select condition is a function argument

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
func.func @sparse_select(%arga: tensor<4x4xf64, #DCSR>, %argb: tensor<4x4xf64, #DCSR>, %cond: i1) -> tensor<4x4xf64, #DCSR> {
  %xv = tensor.empty() : tensor<4x4xf64, #DCSR>
  %0 = linalg.generic #sel_trait
     ins(%arga, %argb: tensor<4x4xf64, #DCSR>, tensor<4x4xf64, #DCSR>)
      outs(%xv: tensor<4x4xf64, #DCSR>) {
      ^bb(%a: f64, %b: f64, %x: f64):
        %1 = arith.select %cond, %a, %b : f64
        linalg.yield %1 : f64
  } -> tensor<4x4xf64, #DCSR>
  return %0 : tensor<4x4xf64, #DCSR>
}
```

Command:
```console
$ mlir-opt select.mlir --sparsification-and-bufferization
```

This is `@sparse_select` of `mlir/test/Dialect/SparseTensor/pre_rewriting.mlir`, with the dense condition tensor replaced by a scalar argument. `--pre-sparsification-rewrite` alone asserts too.

## Expected behaviour

The condition is a loop invariant, so the select is rewritten to `sparse_tensor.binary`, as it is when the condition is computed in the function body (`%c = arith.xori %cond, %true`).

## Actual behaviour

```
DestinationStyleOpInterface.h.inc:338: ::mlir::OpOperand *mlir::detail::DestinationStyleOpInterfaceTrait<mlir::linalg::GenericOp>::getDpsInputOperand(int64_t) [ConcreteOp = mlir::linalg::GenericOp]: Assertion `i >= 0 && i < (*static_cast<ConcreteOp *>(this))->getNumOperands() - numInits && "invalid index"' failed.
```

If `%cond` is the first argument of the function, nothing asserts, but the select is not rewritten and the pipeline fails:

```
error: failed to legalize unresolved target materialization from ('tensor<4x4xf64, #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : compressed, d1 : compressed) }>>')
```

`--sparsifier` asserts as well. Existing passes write such an op: `--linalg-fuse-elementwise-ops` folds a `linalg.fill` of a scalar `i1` into the select and leaves the function argument as its condition, and `--convert-elementwise-to-linalg --linalg-inline-scalar-operands` turns `arith.select %flag, %a, %b : tensor<4x4xf64, #DCSR>` into the same form. After either, the sparsification asserts in the same place.

## Related issues

Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `GenSemiRingSelect`, `isValFromDenseInputOrInvariant`, `pre-sparsification-rewrite select assertion`, `"invalid index" getDpsInputOperand sparse` on 2026-12-28; no report of this bug found.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the high-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/high-priority).

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`GenSemiRingSelect` uses the number of any block argument as the number of an input of its `linalg.generic`, without asking which block owns the argument:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SparseTensor/Transforms/SparseTensorRewriting.cpp#L595-L601

A function argument whose number is not below the number of inputs asserts. One with a smaller number is judged by an unrelated input. The block argument of the output (`%x`) asserts in the same way.

**Possible fix direction (not tried):**

Index the inputs only for an argument that the body of the op owns and whose number is below the number of inputs. Treat the arguments of other blocks as loop invariants.

</details>
