> **Draft note (delete before filing).** Draft, not filed. F636, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: valid, realistic bufferized `linalg.softmax` (`memref<16x64x256xf32>`, unmodified from upstream `tile-softmax.mlir` and directly produced by upstream `--one-shot-bufferize`) crashes `SoftmaxOp::decomposeOperation` via an assertion in `tensor::getMixedSizes` instead of returning `failure()`. Upstream invokes it through `--transform-interpreter` (`transform.structured.decompose_interface`), and IREE invokes it in `iree-codegen-decompose-softmax`; however, no production pipeline was found that runs softmax decomposition after bufferization (IREE runs it before bufferization), and only an assertions-enabled build was tested.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][linalg] SoftmaxOp::decomposeOperation asserts on memref linalg.softmax instead of returning failure

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

Reproducer 1 — direct memref `linalg.softmax` (using `@softmax_memref` verbatim from `mlir/test/Dialect/Linalg/tile-softmax.mlir`, with `transform.structured.decompose_interface` in place of `tile_using_for`):

`softmax-memref.mlir`:
```mlir
func.func @softmax_memref(%arg0: memref<16x64x256xf32>, %arg1: memref<16x64x256xf32>) {
  linalg.softmax
    dimension(1) ins(%arg0 : memref<16x64x256xf32>) outs(%arg1 : memref<16x64x256xf32>)
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["linalg.softmax"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %1 = transform.structured.decompose_interface %0 : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
```

Command:
```console
$ mlir-opt softmax-memref.mlir --transform-interpreter
```

Reproducer 2 — starting from a tensor `linalg.softmax`, bufferizing with upstream `--one-shot-bufferize`, and then running `--transform-interpreter`:

`softmax-bufferize-then-decompose.mlir`:
```mlir
func.func @softmax_tensor(%arg0: tensor<16x64x256xf32>, %arg1: tensor<16x64x256xf32>) -> tensor<16x64x256xf32> {
  %0 = linalg.softmax
    dimension(1) ins(%arg0 : tensor<16x64x256xf32>) outs(%arg1 : tensor<16x64x256xf32>) -> tensor<16x64x256xf32>
  return %0 : tensor<16x64x256xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["linalg.softmax"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %1 = transform.structured.decompose_interface %0 : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
```

Command:
```console
$ mlir-opt softmax-bufferize-then-decompose.mlir --pass-pipeline='builtin.module(one-shot-bufferize{bufferize-function-boundaries},transform-interpreter)'
```

Caveats:
- The expected fix is a clean `failure()` return rather than decomposing buffer-semantics softmax (the implementation builds `tensor.empty` and tensor-returning `linalg.generic` ops throughout).
- No real end-to-end pipeline was found that runs softmax decomposition after bufferization: IREE's `iree-codegen-decompose-softmax` runs before bufferization in its pipelines (by source inspection), and upstream invokes `SoftmaxOp::decomposeOperation` only through `transform.structured.decompose_interface`.
- Only tested on an assertions-enabled build.

## Expected behaviour

`SoftmaxOp::decomposeOperation` returns `FailureOr<SmallVector<Value>>`, and its callers (such as `transform::DecomposeInterfaceOp::applyToOne`) handle `failure()` cleanly by reporting a silenceable failure / match failure. Since buffer-semantics `linalg.softmax` is valid IR (accepted by the op's `AnyShaped` operands, tested in `tile-softmax.mlir`, and produced by `one-shot-bufferize`), `decomposeOperation` should check for tensor semantics and return `failure()` instead of asserting.

On `softmax-bufferize-then-decompose.mlir` without `--one-shot-bufferize` (i.e. keeping tensor operands), `--transform-interpreter` decomposes the op and exits 0.

## Actual behaviour

Both upstream commands abort with an assertion failure (exit 134):
```
Casting.h:561: decltype(auto) llvm::cast(const From &) [To = mlir::RankedTensorType, From = mlir::Type]: Assertion `isa<To>(Val) && "cast<Ty>() argument of incompatible type!"' failed.
```

Relevant stack frames:
```
mlir::linalg::SoftmaxOp::decomposeOperation(mlir::OpBuilder&) LinalgOps.cpp:3388
mlir::linalg::AggregatedOpInterface::decomposeOperation(mlir::OpBuilder&)
mlir::transform::DecomposeInterfaceOp::applyToOne(...) LinalgTransformOps.cpp:534
```

Downstream, IREE's `iree-codegen-decompose-softmax` pass (checked with `iree-opt` of IREE `d7527a5cff72`) hits the same assertion when run standalone on `@softmax_memref` (`--pass-pipeline='builtin.module(func.func(iree-codegen-decompose-softmax))'`), also through `SoftmaxOp::decomposeOperation`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Related context: PR #97019 (merged 2024-06-30) added bufferization support for `linalg.softmax`, producing memref `linalg.softmax` ops.
- Deduplication check: searched `llvm/llvm-project` issues and PRs for `SoftmaxOp decomposeOperation` and `"linalg.softmax" memref OR decompose`, and checked commits to `mlir/lib/Dialect/Linalg/IR/LinalgOps.cpp` since 2026-12-12 on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`SoftmaxOp::decomposeOperation` calls `tensor::getMixedSizes` on `input` without checking that the operation has tensor semantics (i.e. ranked tensor input and output):

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Linalg/IR/LinalgOps.cpp#L3379-L3391

`tensor::getMixedSizes` unconditionally casts the operand type to `RankedTensorType`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Tensor/IR/TensorOps.cpp#L92-L99

The caller `transform::DecomposeInterfaceOp::applyToOne` already checks for `failed(maybeNewResults)` and turns it into a clean silenceable failure:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Linalg/TransformOps/LinalgTransformOps.cpp#L533-L536

**Possible fix direction (not tried):**

Guard the start of `SoftmaxOp::decomposeOperation` with `if (!hasPureTensorSemantics()) return failure();` (or check that both `input` and `output` are `RankedTensorType`).

</details>
