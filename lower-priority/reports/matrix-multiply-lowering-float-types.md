> Draft, not filed. I do not plan to file it unless someone asks. F443.
> Lower because a contraction of f8 vectors fails with every other contraction lowering of this pass, too, and `arith-emulate-unsupported-floats` before the pass avoids it. The option `vector-contract-lowering=llvmintr` is not the default, and no pipeline was found that sets it.
> [F444](../../mid-priority/reports/matrix-transpose-lowering-element-types.md) (mid priority) is the same omission in the lowering to `llvm.intr.matrix.transpose`. It needs a change of its own.

# [fuzzer-found][mlir][vector] convert-vector-to-llvm with vector-contract-lowering=llvmintr creates an invalid llvm.intr.matrix.multiply for f8 and tf32 elements

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`matmul.mlir`:
```mlir
#matmat_accesses = [
  affine_map<(i, j, k) -> (i, k)>,
  affine_map<(i, j, k) -> (k, j)>,
  affine_map<(i, j, k) -> (i, j)>
]
#matmat_trait = {
  indexing_maps = #matmat_accesses,
  iterator_types = ["parallel", "parallel", "reduction"]
}
func.func @matmul(%arg0: vector<2x4xf8E4M3FN>, %arg1: vector<4x3xf8E4M3FN>, %arg2: vector<2x3xf8E4M3FN>) -> vector<2x3xf8E4M3FN> {
  %0 = vector.contract #matmat_trait %arg0, %arg1, %arg2 : vector<2x4xf8E4M3FN>, vector<4x3xf8E4M3FN> into vector<2x3xf8E4M3FN>
  return %0 : vector<2x3xf8E4M3FN>
}
```

Command:
```console
$ mlir-opt matmul.mlir --convert-vector-to-llvm=vector-contract-lowering=llvmintr
```

This is `@matmul` of `mlir/test/Dialect/Vector/vector-contract-to-matrix-intrinsics-transforms.mlir`. I only changed the element type from `f32` to `f8E4M3FN`. With `tf32` it is the same. I ran the commands on the commit above.

## Expected behaviour

The pattern does not match element types that the LLVM dialect does not have, and the other contraction patterns take the op. For `tf32`, the lowerings `dot`, `outerproduct` and `parallelarith` succeed.

## Actual behaviour

```
matmul.mlir:11:8: error: 'llvm.intr.matrix.multiply' op operand #0 must be LLVM dialect-compatible fixed-length vector type, but got 'vector<8xf8E4M3FN>'
```

With `--verify-each=false` the pass succeeds and leaves the invalid op in its output.

For `f8E4M3FN`, the three other lowerings fail as well, with errors of their own: `'llvm.intr.vector.reduce.fadd' op operand #0 must be floating-point, but got 'i8'` for `dot` and `parallelarith`, and a similar one at `llvm.intr.fmuladd` for `outerproduct`. A change of this pattern alone does not make the f8 contraction work. After `--arith-emulate-unsupported-floats="source-types=f8E4M3FN target-type=f32"` the reproducer succeeds with `llvmintr`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ContractionOpToMatmulOpLowering`, `llvm.intr.matrix.multiply element type`, `vector.contract llvmintr`, `convert-vector-to-llvm f8 matrix multiply`, `convert-vector-to-llvm vector.contract f8`, `vector.contract f8E4M3FN`, `populateVectorContractToMatrixMultiply` on 2026-12-28; no report of this bug found.
- #152287 and #164895 (both open) are about f8 operations of the `arith` dialect that are lowered to LLVM operations on `i8`. That is another conversion.
- PR #102225 and PR #226024 (both merged) made this pattern reject scalable vectors. They do not touch the element type.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`ContractionOpToMatmulOpLowering` checks the element type with `isIntOrFloat()`, which is true for every floating-point type of MLIR:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/VectorToLLVM/ConvertVectorToLLVM.cpp#L2199-L2201

It then creates the LLVM dialect op on that element type:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/VectorToLLVM/ConvertVectorToLLVM.cpp#L2231-L2248

**Possible fix direction (not tried):**

Accept only signless integers and the floating-point types of the LLVM dialect. Converting the element type instead would be wrong here: the type converter turns f8 into `i8`, and the product would then be computed on integers.

</details>
