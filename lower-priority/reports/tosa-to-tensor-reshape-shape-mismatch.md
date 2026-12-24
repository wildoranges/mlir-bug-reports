> Draft, not filed. I do not plan to file it unless someone asks. F314.
> Lower because the input is not valid: the description of `tosa.reshape` says that the values stay the same, so the number of elements must be the same too. The report asks for an error instead of an assertion. Nothing was found that produces such a `tosa.reshape`. The default `--tosa-to-linalg-pipeline` rejects it, but `iree-compile` runs this pass before `tosa-validate` and asserts.

# [fuzzer-found][mlir][tosa] tosa-to-tensor asserts again when the shape of tosa.reshape does not match the number of elements (#107969, #108151), since the check moved from the verifier to tosa-validate

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`reshape.mlir` reshapes 8 elements into `2x2`:
```mlir
func.func @test_reshape_2d_same_s2d_explicit(%arg0: tensor<2x4xf32>) -> tensor<?x2xf32> {
  %s = tosa.const_shape values(dense<[2, 2]> : tensor<2xindex>) : () -> !tosa.shape<2>
  %0 = "tosa.reshape"(%arg0, %s) : (tensor<2x4xf32>, !tosa.shape<2>) -> tensor<?x2xf32>
  return %0 : tensor<?x2xf32>
}
```

Command:
```console
$ mlir-opt reshape.mlir --pass-pipeline='builtin.module(func.func(tosa-to-tensor))'
```

This is `@test_reshape_2d_same_s2d_explicit` of `mlir/test/Conversion/TosaToTensor/tosa-to-tensor.mlir`. I only changed the shape constant from `[4, 2]` to `[2, 2]`. I ran the command on the commit above.

## Expected behaviour

An error. The input is not valid, but the op verifies, and neither the documentation of the pass nor that of the op says that `tosa-validate` has to run first.

## Actual behaviour

```
TosaToTensor.cpp:201: SmallVector<ReassociationExprs> (anonymous namespace)::createReassociationMapForCollapse(OpBuilder &, Type, Type): Assertion `currSrcDim == srcShape.size() && currDstDim == dstShape.size()' failed.
```

Other shape constants reach other places:

| Shape constant | Result |
|---|---|
| `[2, 2]` | assertion in `createReassociationMapForCollapse`, line 201 |
| `[1, 2]`, `[16, 2]` | assertions in `inferReshapeCollapsedType`, lines 146 and 149 |
| `[3, 2]` | `error: 'tensor.collapse_shape' op number of elements must be preserved: 8 != 1` |

These four functions of `mlir/test/Dialect/Tosa/tosa-validation-invalid.mlir`, unmodified, fail as well: `@test_reshape_invalid_tensor_dim` aborts with "invalid tensor dimension size" (also after `tosa-infer-shapes`), and the ones with a zero size, with another number of elements, and with an inconsistent result shape give invalid `tensor` ops.

`iree-compile` (`d7527a5cff72`) has the same assertion for `reshape.mlir`, because IREE runs this pass before `tosa-validate`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `tosa-to-tensor reshape`, `inferReshapeCollapsedType`, `createReassociationMapForCollapse`, `tosa.reshape "cannot reshape"` on 2026-12-23; no report of this bug found.
- #107969 and #108151 reported these assertions in 2024. PR #109301 fixed them with checks in the verifier.
- PR #239046 (merged 2026-11-17, part of #233457) moved these checks to `tosa-validate`, because a verifier should only look at its own op. PR #243920 brought the comparison with a static result type back into the verifier. Here the result type is dynamic.
- #243225 (open) is about unranked inputs of the same pass.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The lowering still relies on the old checks. Its comments say so ("Static shapes are guaranteed to be compatible by the op verifier"):

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/TosaToTensor/TosaToTensor.cpp#L143-L150

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/TosaToTensor/TosaToTensor.cpp#L198-L202

**Possible fix direction:**

Check the shape constant in the pattern: at most one negative size, the same number of elements as the input, and a result that can be cast to the declared type. As a local experiment I did that. All these inputs then fail with "failed to legalize operation 'tosa.reshape'", and the tests in `Dialect/{Affine,Arith,Func,GPU,Linalg,MemRef,SCF,SparseTensor,SPIRV,Tensor,Tosa,Vector,XeGPU}`, `Conversion` and `Transforms` give the same results as before.

</details>
