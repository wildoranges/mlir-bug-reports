> **Draft note (delete before filing).** Draft, not filed. F177, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `--convert-vector-to-llvm=vector-contract-lowering=parallelarith` crashes on a valid 0-D `vector.contract`, and the upstream vectorizer writes one with `create_named_contraction`; both options are off by default, and no pipeline that turns both on was found.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][Vector] ContractOpToElementwise (parallelarith) crashes or emits invalid IR on 0-D vector vector.contract

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

Minimal reproducer `zero_d_f32.mlir` (from `@parallel_contract_lowering_scalar` in `mlir/test/Dialect/Vector/vector-contract-to-parallel-arith-transforms.mlir`, changing only the accumulator and result type from `f32` to `vector<f32>`):

```mlir
func.func @parallel_contract_lowering_0d(%arg0: vector<1x1xf32>, %arg1: vector<1x1xf32>, %arg2: vector<f32>) -> vector<f32> {
  %0 = vector.contract {
    indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                     affine_map<(d0, d1) -> (d0, d1)>,
                     affine_map<(d0, d1) -> ()>],
    iterator_types = ["reduction", "reduction"], kind = #vector.kind<add>}
  %arg0, %arg1, %arg2 : vector<1x1xf32>, vector<1x1xf32> into vector<f32>
  return %0 : vector<f32>
}
```

Command:
```console
$ mlir-opt zero_d_f32.mlir --convert-vector-to-llvm=vector-contract-lowering=parallelarith
```

The same 0-D `vector.contract` is emitted from `linalg.dot` when tiled to unit reduction size and vectorized with `create_named_contraction` (`linalg_dot.mlir`):

```mlir
func.func @dot_tiled(%A: memref<8xf32>, %B: memref<8xf32>, %C: memref<f32>) {
  linalg.dot ins(%A, %B : memref<8xf32>, memref<8xf32>) outs(%C : memref<f32>)
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["linalg.dot"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %tiled, %loop = transform.structured.tile_using_for %0 tile_sizes [1] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.structured.vectorize %tiled create_named_contraction : !transform.any_op
    transform.yield
  }
}
```

Command:
```console
$ mlir-opt linalg_dot.mlir --transform-interpreter --convert-vector-to-llvm=vector-contract-lowering=parallelarith
```

Integer variant `zero_d_i32.mlir`:

```mlir
func.func @parallel_contract_lowering_0d_i32(%arg0: vector<1x1xi32>, %arg1: vector<1x1xi32>, %arg2: vector<i32>) -> vector<i32> {
  %0 = vector.contract {
    indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                     affine_map<(d0, d1) -> (d0, d1)>,
                     affine_map<(d0, d1) -> ()>],
    iterator_types = ["reduction", "reduction"], kind = #vector.kind<add>}
  %arg0, %arg1, %arg2 : vector<1x1xi32>, vector<1x1xi32> into vector<i32>
  return %0 : vector<i32>
}
```

Command:
```console
$ mlir-opt zero_d_i32.mlir --convert-vector-to-llvm=vector-contract-lowering=parallelarith
```

## Expected behaviour

All three inputs lower cleanly, just as they do with `--convert-vector-to-llvm=vector-contract-lowering=dot`, and as `@parallel_contract_lowering_scalar` (with scalar `f32` acc/res) does with `vector-contract-lowering=parallelarith`. `vector.contract` explicitly allows a 0-D vector accumulator and result when there are no free or batch dimensions (added in #234638).

## Actual behaviour

For `zero_d_f32.mlir` and `linalg_dot.mlir`:
```
Casting.h:561: decltype(auto) llvm::cast(const From &) [To = mlir::detail::TypedValue<mlir::VectorType>, From = mlir::Value]: Assertion `isa<To>(Val) && "cast<Ty>() argument of incompatible type!"' failed.
```
The assertion fires in `VectorFMAOpNDRewritePattern::matchAndRewrite` on an invalid `vector.fma` with `(f32, f32, vector<f32>)` operands created earlier in the same greedy rewrite loop. Running only `transform.apply_patterns.vector.lower_contraction lowering_strategy = "parallelarith"` via `--transform-interpreter` fails verification with:
```
error: 'vector.fma' op operand #0 must be vector of floating-point values, but got 'f32'
note: see current operation: %2 = "vector.fma"(%0, %1, %arg2) : (f32, f32, vector<f32>) -> vector<f32>
```

For `zero_d_i32.mlir`:
```
error: 'arith.addi' op requires the same type for all operands and results
note: see current operation: %9 = "arith.addi"(%8, %arg2) <{overflowFlags = #arith.overflow<none>}> : (i32, vector<i32>) -> i32
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Related PR: #234638 (merged 2026-11-10) added 0-D vector acc/res support to `vector.contract` and `ContractionOpLowering::lowerReduction`, but did not update `ContractOpToElementwise`.
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ContractOpToElementwise`, `"vector.contract" parallelarith`, `"vector.contract" "0-D"`, `VectorFMAOpNDRewritePattern`, `createContractArithOp`, `"vector.contract" "vector<f32>"`, and `"vector.contract" "rank-0"` on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

When all dimensions of `vector.contract` are size-1 reductions (`numParallelDims == 0`), `ContractOpToElementwise::matchAndRewriteMaskableOp` extracts all reduction dimensions from `newLhs` and `newRhs`, producing scalar values, and passes them alongside `contractOp.getAcc()` directly to `createContractArithOp`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/LowerVectorContract.cpp#L875-L886

When `acc` has 0-D vector type (`vector<f32>` or `vector<i32>`):
- For floating-point `add`, `createContractArithOp` sees `isa<VectorType>(acc.getType())` and creates `vector::FMAOp` with scalar `x`, `y` and 0-D vector `acc`:
  https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/LowerVectorContract.cpp#L166-L173
  In `--convert-vector-to-llvm`, `VectorFMAOpNDRewritePattern` then calls `op.getVectorType()` (`cast<VectorType>(getLhs().getType())`), asserting on the scalar `f32` operand.
- For integers, `createContractArithOp` multiplies scalar `x` and `y` with `arith.muli` and passes scalar `mul` with 0-D vector `acc` to `makeArithReduction`, emitting an invalid `arith.addi`:
  https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/LowerVectorContract.cpp#L156-L180

**Possible fix direction (not tried):**

In `ContractOpToElementwise::matchAndRewriteMaskableOp`, when `acc` is a 0-D `VectorType`, extract the scalar from `acc` before calling `createContractArithOp` and broadcast the scalar result back to the 0-D vector type (matching `ContractionOpLowering::lowerReduction`), or broadcast `newLhs` and `newRhs` to the 0-D vector type:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/LowerVectorContract.cpp#L1123-L1133

</details>
