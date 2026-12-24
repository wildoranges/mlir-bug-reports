> Draft, not filed. I do not plan to file it unless someone asks. F312.
> Lower because it needs a `dense_resource` constant with a dynamic type (`dense<...>` does not allow one), and nothing was found that produces it. The pass is in the default `--tosa-to-linalg-pipeline`, but this input fails there earlier, in another pass.

# [fuzzer-found][mlir][tosa] tosa-layerwise-constant-fold asserts on tosa.transpose of a dense_resource constant with a dynamic shape

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`transpose.mlir`:
```mlir
func.func @transpose_fold_dense_resource() -> tensor<2x2xf32> {
  %0 = "tosa.const"() <{values = dense_resource<resource> : tensor<?x2xf32>}> : () -> tensor<?x2xf32>

  %2 = tosa.transpose %0 perms([1, 0]): (tensor<?x2xf32>) -> tensor<2x2xf32>
  return %2 : tensor<2x2xf32>
}
{-#
  dialect_resources: {
    builtin: {
      resource: "0x040000003f800000400000004040000040800000"
    }
  }
#-}
```

Command:
```console
$ mlir-opt transpose.mlir --tosa-layerwise-constant-fold
```

This is `@transpose_fold_dense_resource` of `mlir/test/Dialect/Tosa/tosa-layerwise-constant-fold-dense-resource.mlir`. I only changed the type of the constant from `tensor<2x2xf32>` to `tensor<?x2xf32>`. `tosa-convert-integer-types-bitwidth.mlir` has a `dense_resource` constant with a dynamic type as well. I ran the command on the commit above.

## Expected behaviour

The transpose is left as it is.

## Actual behaviour

```
BuiltinTypeInterfaces.h.inc:638: int64_t mlir::ShapedType::getNumElements() const: Assertion `hasStaticShape() && "cannot get element count of dynamic shaped type"' failed.
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `TosaFoldConstantTranspose`, `tosa-layerwise-constant-fold transpose dynamic`, `"cannot get element count of dynamic shaped type" tosa` on 2026-12-23; no report of this bug found.
- PR #188188 (merged) added checks for unranked and dynamic shapes to the TOSA folds. In this pattern it only checks the result.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`TosaFoldConstantTranspose` checks that the **result** has a static shape:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Tosa/Transforms/TosaFolders.cpp#L278-L299

`transposeValues` then asks the **input** type for its number of elements:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Tosa/Transforms/TosaFolders.cpp#L133-L142

**Possible fix direction:**

Check the input type as well. As a local experiment I did that. The transpose then stays, and the tests in `Dialect/{Affine,Arith,Func,GPU,Linalg,MemRef,SCF,SparseTensor,SPIRV,Tensor,Tosa,Vector,XeGPU}`, `Conversion` and `Transforms` give the same results as before.

</details>
