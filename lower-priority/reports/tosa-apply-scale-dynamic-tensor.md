> Draft, not filed. I do not plan to file it unless someone asks. F416.
> Lower because the reproducer uses `tosa.apply_scale` on whole tensors, and its summary calls it a "scalar operator": the three upstream lowerings that create it use scalars inside a `linalg.generic`, and its upstream conversion tests use scalars and vectors.
> IREE runs this pass with the option; `iree-opt` asserts on the reproducer in the same way (IREE `d7527a5cff72`).

# [fuzzer-found][mlir][tosa] tosa-to-arith asserts on a tosa.apply_scale of tensors with a dynamic shape

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`apply_scale.mlir`:
```mlir
func.func @apply_scale_test_dynamic(%arg0 : tensor<?xi32>, %arg1 : tensor<?xi32>, %arg2 : tensor<?xi8>) -> (tensor<?xi32>) {
  %res = tosa.apply_scale %arg0, %arg1, %arg2 rounding_mode<DOUBLE_ROUND> : (tensor<?xi32>, tensor<?xi32>, tensor<?xi8>) -> tensor<?xi32>
  return %res : tensor<?xi32>
}
```

Command:
```console
$ mlir-opt apply_scale.mlir --tosa-to-arith=include-apply-rescale=true
```

This is `@apply_scale_test_vector` of `mlir/test/Conversion/TosaToArith/tosa-to-arith.mlir`, with `tensor<?x...>` in place of `vector<4x...>`. `tensor<*x...>` gives the same assertion, and so do both inputs with `use-32-bit=true`. A comment at the TOSA tensor types says that shape inference should remove unranked tensors first; the reproducer above is ranked.

## Expected behaviour

`failed to legalize operation 'tosa.apply_scale'`, as for the rounding modes that the pass does not support. The operand types of `tosa.apply_scale` accept tensors, also with dynamic dimensions, and with `tensor<4x...>` the command succeeds.

## Actual behaviour

```
BuiltinAttributes.cpp:1213: static DenseElementsAttr mlir::DenseTypedElementsAttr::getRaw(ShapedType, ArrayRef<char>): Assertion `type.hasStaticShape() && "type must have static shape"' failed.
```

On the stack are `getConstantAttr`, `getConstantValue` and `ApplyScaleGenericOpConverter::matchAndRewrite`; with `use-32-bit=true` it is `ApplyScale32BitOpConverter::matchAndRewrite`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `tosa.apply_scale unranked`, `"tosa.apply_scale" crash`, `tosa-to-arith assertion static shape`, `tosa-to-arith apply_scale`, `"tosa.apply_scale" dynamic tensor`, `TosaToArith getConstantAttr`, `ApplyScaleGenericOpConverter`, `ApplyScale32BitOpConverter` on 2026-12-28; no report of this bug found.
- PR #251977 (merged 2026-12-16) made the lowering of `tosa.rescale` reject unranked tensors instead of asserting.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The constants of both patterns are created with the shape of the value or of the result, which only works for a static shape:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/TosaToArith/TosaToArith.cpp#L42-L47

Neither pattern checks the shape first:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/TosaToArith/TosaToArith.cpp#L77-L84

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/TosaToArith/TosaToArith.cpp#L139-L158

**Possible fix direction (hypothesis, not compiled):**

Return `notifyMatchFailure` in both patterns if the type of the value or of the result is a `ShapedType` without a static shape.

</details>
