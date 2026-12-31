> **Draft, not filed.** F378, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High because `--convert-vector-to-llvm` fails on valid IR that existing code writes: the Linalg vectorizer makes this `vector.contract` from a `linalg.generic` on `index`. The passes `iree-codegen-generic-vectorization` and `iree-llvmcpu-virtual-vector-lowering` of IREE, run one after the other, end with the same error.
> Against it: it is an error, not wrong code. The description of `vector.contract` lists the kind `add` for integers and floats and does not mention `index`; but the description of the `index` type calls it a signless integer, and the verifier names it. The `linalg.generic` is hand-written, and no program was found that sums up products of `index` values. A whole `iree-compile` of such a program does not get there: it stops earlier on an assertion of its own about `index`. So do not name `iree-compile` as affected.

# [fuzzer-found][mlir][vector] Lowering vector.contract with index elements creates arith.mulf and arith.addf (invalid IR in convert-vector-to-llvm)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`dot.mlir`, a dot product of `index` values that the upstream vectorizer turns into a `vector.contract`:
```mlir
#v = affine_map<(i) -> (i)>
#s = affine_map<(i) -> ()>
func.func @dot(%a: tensor<4xindex>, %b: tensor<4xindex>, %acc: tensor<index>) -> tensor<index> {
  %0 = linalg.generic {indexing_maps = [#v, #v, #s], iterator_types = ["reduction"]}
    ins(%a, %b : tensor<4xindex>, tensor<4xindex>) outs(%acc : tensor<index>) {
  ^bb0(%x: index, %y: index, %z: index):
    %m = arith.muli %x, %y : index
    %r = arith.addi %z, %m : index
    linalg.yield %r : index
  } -> tensor<index>
  return %0 : tensor<index>
}
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%m: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["linalg.generic"]} in %m : (!transform.any_op) -> !transform.any_op
    %1 = transform.get_parent_op %0 <isolated_from_above> : (!transform.any_op) -> !transform.any_op
    %2 = transform.structured.vectorize_children_and_apply_patterns %1 : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
```

Command:
```console
$ mlir-opt dot.mlir --transform-interpreter --convert-vector-to-llvm
```

A matrix-vector product goes through another function with the same mistake. `matvec.mlir`:
```mlir
#matvec_accesses = [
  affine_map<(i, j) -> (i, j)>,
  affine_map<(i, j) -> (j)>,
  affine_map<(i, j) -> (i)>
]
#matvec_trait = {
  indexing_maps = #matvec_accesses,
  iterator_types = ["parallel", "reduction"]
}
func.func @extract_contract2_int(%arg0: vector<2x3xindex>,
                        %arg1: vector<3xindex>,
                        %arg2: vector<2xindex>) -> vector<2xindex> {
  %0 = vector.contract #matvec_trait %arg0, %arg1, %arg2
    : vector<2x3xindex>, vector<3xindex> into vector<2xindex>
  return %0 : vector<2xindex>
}
```

```console
$ mlir-opt matvec.mlir --convert-vector-to-llvm
```

This is `@extract_contract2_int` of `mlir/test/Dialect/Vector/vector-contract-to-dot-transforms.mlir` with `index` in place of `i32`. I ran the commands on the commit above.

## Expected behaviour

The products and sums use `arith.muli` and `arith.addi`, as with `i32` and `i64`. The verifier of `vector.contract` accepts `index` for the kind `add`, and the description of the `index` type calls it a signless integer.

## Actual behaviour

```
dot.mlir:8:10: error: 'arith.mulf' op operand #0 must be floating-point-like, but got 'vector<4xindex>'
```

```
matvec.mlir:13:8: error: 'arith.mulf' op operand #0 must be floating-point-like, but got 'vector<3xindex>'
```

The verifier stops at the first one. With `--verify-each=false`, the output for `matvec.mlir` has two `arith.mulf` and one `arith.addf`, all on `index` vectors.

`matvec.mlir` is lowered correctly with `--convert-vector-to-llvm=vector-contract-lowering=outerproduct`, which takes another path.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ContractionOpToDotLowering`, `vector.contract lowerReduction index`, `vector.contract index arith.mulf`, `vector.contract index element type`, `vector.contract integer index mulf invalid`, `vector.contract index crash` on 2026-12-25; no report of this bug found.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

Two functions decide between integer and floating-point arithmetic with `isa<IntegerType>`, which is false for `IndexType`. `ContractionOpLowering::lowerReduction`, used for the dot product with every lowering strategy:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/LowerVectorContract.cpp#L1096

`ContractionOpToDotLowering`, used for matrix products with the default strategy:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/LowerVectorContract.cpp#L738

The two other places of this file that make the same decision include `index`: `isIntOrIndex()` in line 872 and `isa<IntegerType, IndexType>` in line 1192.

**Possible fix direction:**

Use `isIntOrIndex()` in both places. I have not tried it.

</details>
