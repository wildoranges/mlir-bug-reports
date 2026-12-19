# [fuzzer-found][mlir][tosa] tosa-to-linalg: GatherConverter takes the dynamic sizes of tensor.empty from the operands but its shape from the result (invalid IR; iree-compile fails on a valid program)

## LLVM version and environment

- Commit: `9c9fd7bb3d833bb2d52531da7a324b8a7166ffac` (2026-12-19)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`repro.mlir` (the values are more dynamic than the result):
```mlir
func.func @gather_dyn_values(%values: tensor<1x2x?xf32>, %indices: tensor<1x2xi32>) -> tensor<1x2x2xf32> {
  %0 = tosa.gather %values, %indices : (tensor<1x2x?xf32>, tensor<1x2xi32>) -> tensor<1x2x2xf32>
  return %0 : tensor<1x2x2xf32>
}
```

`repro2.mlir` (the result is more dynamic than the operands):
```mlir
func.func @gather_dyn_result(%values: tensor<1x2x2xf32>, %indices: tensor<1x2xi32>) -> tensor<1x2x?xf32> {
  %0 = tosa.gather %values, %indices : (tensor<1x2x2xf32>, tensor<1x2xi32>) -> tensor<1x2x?xf32>
  return %0 : tensor<1x2x?xf32>
}
```

Commands:
```console
$ mlir-opt repro.mlir -o /dev/null && echo verifies
$ mlir-opt repro.mlir --pass-pipeline='builtin.module(func.func(tosa-to-linalg))'
$ mlir-opt repro2.mlir --pass-pipeline='builtin.module(func.func(tosa-to-linalg))'
$ mlir-opt repro.mlir --tosa-to-linalg-pipeline=validation=false
```

Both inputs are valid: `tosa::GatherOp::verify` only compares a dimension when it is static on both sides, so a result that is more or less dynamic than the operands is accepted. I ran these commands on the commit above.

**How such input arises.** IREE's own end-to-end test `tests/e2e/tosa_ops/gather.mlir` (function `gather_float`) becomes this input when its `values` constant is passed through one `tensor.cast` that relaxes `tensor<1x2x2xf32>` to `tensor<1x2x?xf32>`; the runtime size is still 2. That program passes IREE's own TOSA validation (IREE attaches a TOSA target with `extensions = {"dynamic", "doubleround"}` and `level = none` before `tosa-validate`) and then fails in `tosa-to-linalg`:

```mlir
func.func @gather_float() {
  %0 = arith.constant dense<[[[1.0, 2.0], [3.0, 4.0]]]> : tensor<1x2x2xf32>
  %1 = "tosa.const"() { values = dense<[[1, 0]]> : tensor<1x2xi32> } : ()  -> (tensor<1x2xi32>)
  %c = tensor.cast %0 : tensor<1x2x2xf32> to tensor<1x2x?xf32>
  %2 = tosa.gather %c, %1 : (tensor<1x2x?xf32>, tensor<1x2xi32>) -> tensor<1x2x2xf32>
  check.expect_eq_const(%2, dense<[[[3.0, 4.0], [1.0, 2.0]]]> : tensor<1x2x2xf32>) : tensor<1x2x2xf32>
  return
}
```

```console
$ iree-compile --output-format=vm-bytecode --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=generic gather.mlir -o gather.vmfb
gather.mlir:5:8: error: 'tensor.empty' op incorrect number of dynamic sizes, has 1, expected 0
  %2 = tosa.gather %c, %1 : (tensor<1x2x?xf32>, tensor<1x2xi32>) -> tensor<1x2x2xf32>
       ^
gather.mlir:5:8: note: see current operation: %6 = "tensor.empty"(%5) : (index) -> tensor<1x2x2xf32>
```

This was run on 2026-12-19 with IREE `d7527a5cff72` (assertions on). Its bundled llvm-project (`d894eac409`) has the same `GatherConverter` as the commit above. The same test without the `tensor.cast` compiles cleanly. With `--mlir-print-ir-after-failure`, the failing pass is `TosaToLinalg` inside IREE's input conversion.

## Expected behaviour

`tosa-to-linalg` should produce valid IR for both inputs: the `tensor.empty` that receives the gather result should have one dynamic size per dynamic dimension of the *result* type, as the other TOSA lowerings do (`tosa.matmul` and `tosa.conv2d` were fixed this way in PR #72724 and PR #73240). If the shapes are unsupported, the pattern should fail to match instead of producing invalid IR.

## Actual behaviour

The conversion creates a `tensor.empty` whose type is the result type but whose dynamic-size operands come from the operands, so the verifier rejects the pass output. With `repro.mlir` it has one dynamic size too many, with `repro2.mlir` one too few:

```console
$ mlir-opt repro.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt repro.mlir '--pass-pipeline=builtin.module(func.func(tosa-to-linalg))'
repro.mlir:2:8: error: 'tensor.empty' op incorrect number of dynamic sizes, has 1, expected 0
  %0 = tosa.gather %values, %indices : (tensor<1x2x?xf32>, tensor<1x2xi32>) -> tensor<1x2x2xf32>
       ^
repro.mlir:2:8: note: see current operation: %2 = "tensor.empty"(%1) : (index) -> tensor<1x2x2xf32>
$ mlir-opt repro2.mlir '--pass-pipeline=builtin.module(func.func(tosa-to-linalg))'
repro2.mlir:2:8: error: 'tensor.empty' op incorrect number of dynamic sizes, has 0, expected 1
  %0 = tosa.gather %values, %indices : (tensor<1x2x2xf32>, tensor<1x2xi32>) -> tensor<1x2x?xf32>
       ^
repro2.mlir:2:8: note: see current operation: %0 = "tensor.empty"() : () -> tensor<1x2x?xf32>
$ mlir-opt repro.mlir --tosa-to-linalg-pipeline=validation=false
repro.mlir:2:8: error: 'tensor.empty' op incorrect number of dynamic sizes, has 1, expected 0
  %0 = tosa.gather %values, %indices : (tensor<1x2x?xf32>, tensor<1x2xi32>) -> tensor<1x2x2xf32>
       ^
repro.mlir:2:8: note: see current operation: %2 = "tensor.empty"(%1) : (index) -> tensor<1x2x2xf32>
```

The upstream `tosa-to-linalg-pipeline` with its default options rejects `repro.mlir` earlier, because the default validation targets TOSA 1.0 (`level=8k`), which rejects dynamic dimensions:

```console
$ mlir-opt repro.mlir --tosa-to-linalg-pipeline
repro.mlir:2:8: error: 'tosa.gather' op failed level check: operand shape dimension cannot be dynamic when targeting TOSA specification version 1.0 or below
  %0 = tosa.gather %values, %indices : (tensor<1x2x?xf32>, tensor<1x2xi32>) -> tensor<1x2x2xf32>
       ^
repro.mlir:2:8: note: see current operation: %0 = "tosa.gather"(%arg0, %arg1) : (tensor<1x2x?xf32>, tensor<1x2xi32>) -> tensor<1x2x2xf32>
```

With TOSA 1.1 validation enabled (`--pass-pipeline='builtin.module(tosa-attach-target{specification_version=1.1.draft profiles=pro_fp extensions=dynamic}, tosa-validate, func.func(tosa-to-linalg))'`), `repro.mlir` passes `tosa-validate` and fails with the same `tensor.empty` verifier error in `tosa-to-linalg`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: Searched open and closed `llvm/llvm-project` issues and PRs for `GatherConverter`, `inferDynamicDimsForGather`, `tosa.gather tensor.empty` and `"incorrect number of dynamic sizes" tosa` on 2026-12-19; no report about `tosa.gather`.
- Same class, fixed for other ops: PR #72724 (`tosa.matmul`, 2023) and PR #73240 (`tosa.conv2d`, 2023). #64000 (closed) reported the same verifier error for an elementwise op.

## AI Declaration

This testcase was generated by an automated MLIR testing tool that I am developing; some of its steps use AI. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`GatherConverter::matchAndRewrite` collects dynamic sizes with `inferDynamicDimsForGather`, which pushes one value for each dynamic dimension of the *operands* (values dim 0, indices dim 1, values dim 2), and then creates the empty tensor from the *result* shape:

https://github.com/llvm/llvm-project/blob/9c9fd7bb3d833bb2d52531da7a324b8a7166ffac/mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp#L2948-L2957

https://github.com/llvm/llvm-project/blob/9c9fd7bb3d833bb2d52531da7a324b8a7166ffac/mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp#L2984-L3000

`tensor::EmptyOp::verify` requires exactly one size per dynamic dimension of its type, so any mismatch between operand and result dynamism is rejected.

**Possible fix direction (hypothesis):**

Take a dynamic size only for the dimensions that are dynamic in `resultTy` (reading the size from the corresponding operand dimension), as `RowGatherConverter` in the same file already does:

https://github.com/llvm/llvm-project/blob/9c9fd7bb3d833bb2d52531da7a324b8a7166ffac/mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp#L3024-L3040

</details>
