# [fuzzer-found][mlir][tosa] The canonicalization of a no-op tosa.clamp returns the input although its type differs from the result type (invalid IR; iree-compile fails on a valid program)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux
- IREE runs: `d7527a5cff72` (assertions on); its bundled llvm-project (`d894eac409`) has the same code for `ClampIsNoOp`

## Reproducer

`int8.mlir` is `@clamp_int8_is_noop` of `mlir/test/Dialect/Tosa/canonicalize.mlir`; I only changed the size of the result from 4 to `?`:
```mlir
func.func @clamp_int8_is_noop(%arg0: tensor<4xi8>) -> tensor<?xi8> {
  %0 = tosa.clamp %arg0 min_val(-128 : i8) max_val(127 : i8) :  (tensor<4xi8>) -> tensor<?xi8>
  return %0 : tensor<?xi8>
}
```

`int8-dynamic-input.mlir` is the other direction:
```mlir
func.func @clamp_int8_is_noop(%arg0: tensor<?xi8>) -> tensor<4xi8> {
  %0 = tosa.clamp %arg0 min_val(-128 : i8) max_val(127 : i8) :  (tensor<?xi8>) -> tensor<4xi8>
  return %0 : tensor<4xi8>
}
```

Commands:
```console
$ mlir-opt int8.mlir --canonicalize
$ mlir-opt int8.mlir --tosa-to-linalg-pipeline
$ iree-compile --output-format=vm-bytecode --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=generic int8.mlir -o out.vmfb
$ mlir-opt int8-dynamic-input.mlir --pass-pipeline='builtin.module(func.func(tosa-infer-shapes,canonicalize))'
```

Both inputs verify, because `tosa.clamp` only requires compatible shapes, and both pass `tosa-validate` for TOSA 1.1 with the `dynamic` extension.

**How such input arises.** The lowerings of two frontends write a `tosa.clamp` that covers the whole range and keep the types of the op they convert. torch-mlir (`9a0121c40073`, `--convert-torch-to-tosa`) turns `torch.aten.clamp` with the lower bound -128 and no upper bound, from `!torch.vtensor<[4],si8>` to `!torch.vtensor<[?],si8>`, into `tosa.clamp %0 min_val(-128 : i8) max_val(127 : i8) : (tensor<4xi8>) -> tensor<?xi8>`. onnx-mlir (`7c83c0353aa5`, `--convert-onnx-to-tosa`) does the same for an `onnx.Clip` without bounds from `tensor<?xi8>` to `tensor<4xi8>`. In torch-mlir the next pass of `--torch-backend-to-tosa-backend-pipeline`, `tosa-layerwise-constant-fold`, uses the canonicalization patterns of TOSA and fails with `operand and result must have the same size and dtype`; with the lower bound -127 it succeeds. I wrote both of these inputs by hand, and their operand and result shapes already differ.

## Expected behaviour

The canonicalizer keeps the IR valid: it leaves the clamp alone, or it inserts a `tensor.cast` to the result type. With `min_val(-127 : i8)` instead of `min_val(-128 : i8)`, which is not a no-op, `int8.mlir` goes through all of the commands.

## Actual behaviour

The first three commands fail with the same error:
```
int8.mlir:3:3: error: type of return operand 0 ('tensor<4xi8>') doesn't match function result type ('tensor<?xi8>') in function @clamp_int8_is_noop
  return %0 : tensor<?xi8>
  ^
int8.mlir:3:3: note: see current operation: "func.return"(%arg0) : (tensor<4xi8>) -> ()
```

In `iree-compile` the canonicalizer that the inliner runs is the one that fails. `tosa-infer-shapes` runs later in both pipelines, and it does not help the second input. The fourth command prints:
```
int8-dynamic-input.mlir:3:3: error: type of return operand 0 ('tensor<?xi8>') doesn't match function result type ('tensor<4xi8>') in function @clamp_int8_is_noop
```

The floating-point and the unsigned branch of the pattern behave in the same way: `@clamp_f32_is_noop` and `@clamp_uint8_is_noop` of the same test file fail after the same change.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ClampIsNoOp`, `tosa.clamp canonicalize dynamic`, `tosa.clamp no-op type mismatch`, `tosa.clamp canonicalize crash` and `tosa canonicalize result type mismatch dynamic` on 2026-12-25; no report of this bug found.
- PR #188188 added this check to other TOSA folds. Its description says that returning the operand from a no-op fold is only valid when `operand.getType() == op.getType()`, and that `-tosa-infer-shapes` should handle such cases in a bigger pipeline. It changed `ClampIsNoOp` for unranked inputs, but did not add the check there.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`ClampIsNoOp` replaces the op by its input in three places without comparing the types:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Tosa/IR/TosaCanonicalizations.cpp#L593-L660

`AvgPool2dIsNoOp` in the same file has the check:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Tosa/IR/TosaCanonicalizations.cpp#L281-L284

**Possible fix direction (hypothesis, not compiled):**

Add the check of `AvgPool2dIsNoOp` at the start of `ClampIsNoOp::matchAndRewrite`, or insert a `tensor.cast` when the types differ.

</details>
