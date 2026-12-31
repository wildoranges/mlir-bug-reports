> **Draft note (delete before filing).** Draft, not filed. F029, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid (existing entry F029, same class as F293): registered passes (`--convert-arith-to-spirv`, `--convert-tensor-to-spirv`, `--convert-scf-to-spirv`) assert on valid 1-element `dense_resource` constants (`vector<1xi32>`, `vector<1xf32>`), while 2-element `dense_resource` constants and 1-element `dense` constants convert cleanly. Missing a real producer, and 1-element `dense_resource` constants are uncommon in practice (lower urgency).
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][spirv] convert-arith-to-spirv asserts in ConstantScalarOpPattern on 1-element dense_resource constants

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

Caveats upfront:
- No real program or pipeline was found that feeds a 1-element `dense_resource` constant to this pass. `dense_resource` is typically used for large constants (for instance, torch-mlir's FX importer avoids this form, and its ONNX importer converts back to `dense` when data is present).
- The inputs are modified from an upstream test (`@constant_dense_resource_invalid_buffer` in `mlir/test/Conversion/ArithToSPIRV/arith-to-spirv-unsupported.mlir`).
- If the constant is unused (as in `one-f32.mlir`), running `--canonicalize` beforehand removes it; when used (`one-i32-used.mlir`), `--pass-pipeline='builtin.module(canonicalize,convert-arith-to-spirv)'` still asserts.
- Only tested on an assertions-enabled build.

`one-i32-used.mlir`:
```mlir
module {
func.func @constant_dense_resource_one_element() -> vector<1xi32> {
  %0 = arith.constant dense_resource<dense_resource_test_1xi32> : vector<1xi32>
  return %0 : vector<1xi32>
  }
}
{-#
  dialect_resources: {
    builtin: {
      dense_resource_test_1xi32: "0x0400000054A3B53E"
    }
  }
#-}
```

`one-f32.mlir`:
```mlir
module {
func.func @constant_dense_resource_one_element() {
  %0 = arith.constant dense_resource<dense_resource_test_1xf32> : vector<1xf32>
  return
  }
}
{-#
  dialect_resources: {
    builtin: {
      dense_resource_test_1xf32: "0x0400000054A3B53E"
    }
  }
#-}
```

Commands:
```console
$ mlir-opt one-i32-used.mlir --convert-arith-to-spirv
$ mlir-opt one-f32.mlir --convert-arith-to-spirv
```

`--convert-tensor-to-spirv`, `--convert-scf-to-spirv`, and `--pass-pipeline='builtin.module(canonicalize,convert-arith-to-spirv)'` hit the exact same assertion on `one-i32-used.mlir`. Replacing `dense_resource<...>` with `dense<7> : vector<1xi32>` or changing the type to `vector<2xi32>` (with an 8-byte blob) exits 0.

## Expected behaviour

`ConstantScalarOpPattern` extracts the single element from `DenseResourceElementsAttr` (validating the blob just like `ConstantCompositeOpPattern` does for multi-element constants) or returns match failure cleanly rather than crashing on `cast`.

## Actual behaviour

For `one-i32-used.mlir`:
```
Casting.h:567: decltype(auto) llvm::cast(From &) [To = mlir::IntegerAttr, From = mlir::Attribute]: Assertion `isa<To>(Val) && "cast<Ty>() argument of incompatible type!"' failed.
```

For `one-f32.mlir`:
```
Casting.h:567: decltype(auto) llvm::cast(From &) [To = mlir::FloatAttr, From = mlir::Attribute]: Assertion `isa<To>(Val) && "cast<Ty>() argument of incompatible type!"' failed.
```

Both assertions are reached inside `ConstantScalarOpPattern::matchAndRewrite` (`ArithToSPIRV.cpp`).

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ConstantScalarOpPattern`, `ArithToSPIRV dense_resource` and checked commits to `ArithToSPIRV.cpp` on 2026-12-29; no report of this bug found.
- PR #91318 (merged 2024-05-17) added `DenseResourceElementsAttr` support to `ConstantCompositeOpPattern` for multi-element constants, without updating `ConstantScalarOpPattern`.
- PR #150037 (merged 2025-07-23) fixed the same class of unchecked cast on `DenseResourceElementsAttr` in `vector.shuffle` folding.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`ConstantScalarOpPattern` handles scalar constants and 1-element shaped constants, but only unwraps `DenseElementsAttr`. Any other elements attribute (such as `DenseResourceElementsAttr`) is left as `cstAttr` and then passed directly to `cast<FloatAttr>(cstAttr)` or `cast<IntegerAttr>(cstAttr)`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/ArithToSPIRV/ArithToSPIRV.cpp#L365-L385
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/ArithToSPIRV/ArithToSPIRV.cpp#L418-L426

By contrast, `ConstantCompositeOpPattern` explicitly handles `DenseResourceElementsAttr` and validates its raw buffer before converting it to a `DenseElementsAttr`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/ArithToSPIRV/ArithToSPIRV.cpp#L256-L278

**Possible fix direction (not tried):**

Extract the `DenseResourceElementsAttr` decoding helper from `ConstantCompositeOpPattern` and reuse it in `ConstantScalarOpPattern` (or at minimum check `dyn_cast` / return failure when `cstAttr` is not a scalar attribute).

</details>
