> **Draft note (delete before filing).** F263, mid priority. Not filed. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: valid IR and a pass that downstream projects run (IREE in its StableHLO input pipeline; onnx-mlir uses the patterns), but nothing was found that produces these forms of `shape.shape_of`. IREE is no evidence: the corresponding program with a dynamic result type does not compile either.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][shape] convert-shape-to-std fails on shape.shape_of of an unranked tensor with a static result type, and builds tensor ops on memrefs

## LLVM version and environment

- Commit: `4c1d8c919dca9542fa703245445f8c8523a44d61` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`unranked.mlir`:
```mlir
func.func @f(%a: tensor<*xf32>) -> tensor<3xindex> {
  %s = shape.shape_of %a : tensor<*xf32> -> tensor<3xindex>
  return %s : tensor<3xindex>
}
```

`memref-dynamic.mlir`:
```mlir
func.func @f(%m: memref<?x4xf32>) -> tensor<?xindex> {
  %s = shape.shape_of %m : memref<?x4xf32> -> tensor<?xindex>
  return %s : tensor<?xindex>
}
```

`memref.mlir` is the same function with the result type `tensor<2xindex>`.

Commands:
```console
$ mlir-opt unranked.mlir --convert-shape-to-std
$ mlir-opt memref-dynamic.mlir --convert-shape-to-std
$ mlir-opt memref.mlir --convert-shape-to-std
```

The inputs verify. Three upstream tests in `mlir/test/Dialect/Shape/canonicalize.mlir` have the same forms, and fail in the same way as input of this pass: `@shape_of_from_reshape_dynamic_to_static`, `@shape_of_from_reshape_identical_types` and `@extract_from_shape_of_memref_no_fold`.

I ran the commands shown here and below on the commit above.

## Expected behaviour

The first input should be lowered with a cast to the result type, as for ranked tensors. The memref inputs should be lowered with `memref.rank` and `memref.dim`, or be left alone with a message.

## Actual behaviour

```console
$ mlir-opt unranked.mlir --convert-shape-to-std
unranked.mlir:2:8: error: failed to legalize unresolved materialization from ('tensor<?xindex>') to ('tensor<3xindex>') that remained live after conversion (no type converter specified)
  %s = shape.shape_of %a : tensor<*xf32> -> tensor<3xindex>
       ^
unranked.mlir:2:8: note: see current operation: %2 = "builtin.unrealized_conversion_cast"(%1) : (tensor<?xindex>) -> tensor<3xindex>
unranked.mlir:3:3: note: see existing live user here: func.return %0 : tensor<3xindex>
  return %s : tensor<3xindex>
  ^
$ mlir-opt memref-dynamic.mlir --convert-shape-to-std
memref-dynamic.mlir:2:8: error: 'tensor.rank' op operand #0 must be tensor of any non-token type values, but got 'memref<?x4xf32>'
  %s = shape.shape_of %m : memref<?x4xf32> -> tensor<?xindex>
       ^
memref-dynamic.mlir:2:8: note: see current operation: %0 = "tensor.rank"(%arg0) : (memref<?x4xf32>) -> index
$ mlir-opt memref.mlir --convert-shape-to-std
memref.mlir:2:8: error: failed to legalize unresolved materialization from ('tensor<?xindex>') to ('tensor<2xindex>') that remained live after conversion (no type converter specified)
  %s = shape.shape_of %m : memref<?x4xf32> -> tensor<2xindex>
       ^
memref.mlir:2:8: note: see current operation: %2 = "builtin.unrealized_conversion_cast"(%1) : (tensor<?xindex>) -> tensor<2xindex>
memref.mlir:3:3: note: see existing live user here: "func.return"(%2) : (tensor<2xindex>) -> ()
  return %s : tensor<2xindex>
  ^
```

An unranked tensor with the result type `tensor<?xindex>` is lowered correctly.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `convert-shape-to-std`, `ShapeOfOpConversion`, `shape_of memref` on 2026-12-22; no report of this bug found.
- Related: PR #186270 (2026-03) fixed the canonicalization of `tensor.extract(shape_of(memref))`, which also built a tensor op on a memref.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

Everything that is not a ranked tensor is lowered to `tensor.rank`, `tensor.dim` and a `tensor.generate` of type `tensor<?xindex>`. The result type of the op is not used:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Conversion/ShapeToStandard/ShapeToStandard.cpp#L600-L611

**Possible fix direction (hypothesis):**

Add a `tensor.cast` when the result type is static, and use `memref.rank` and `memref.dim` for memrefs (or do not match them).

</details>
