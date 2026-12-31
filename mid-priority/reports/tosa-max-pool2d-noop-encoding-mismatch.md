> **Draft note (delete before filing).** Draft, not filed. F593, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `canonicalize` (and `--tosa-to-linalg-pipeline`) emits invalid IR on a legal, ordinary `tosa.max_pool2d` whose input has a `#sparse_tensor.encoding` and whose result is dense, while the rest of `--tosa-to-linalg-pipeline` lowers it cleanly; no existing producer was found that emits a 1x1 `tosa.max_pool2d` with differing tensor encodings, which sets the tier.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][TOSA] canonicalize replaces a 1x1 tosa.max_pool2d with its input even when tensor encodings differ

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`max-pool2d-encoding.mlir`:
```mlir
#sparse = #sparse_tensor.encoding<{ map = (d0, d1, d2, d3) -> (d0 : dense, d1 : dense, d2 : dense, d3 : compressed) }>

func.func @max_pool2d_is_noop(%arg0: tensor<10x1x1x3xf32, #sparse>) -> tensor<10x1x1x3xf32> {
  %0 = tosa.max_pool2d %arg0 kernel([1, 1]) stride([1, 1]) pad([0, 0, 0, 0]) : (tensor<10x1x1x3xf32, #sparse>) -> tensor<10x1x1x3xf32>
  return %0 : tensor<10x1x1x3xf32>
}
```

Commands:
```console
$ mlir-opt max-pool2d-encoding.mlir --canonicalize
$ mlir-opt max-pool2d-encoding.mlir --tosa-to-linalg-pipeline
```

This is adapted from `@max_pool2d_is_noop` in `mlir/test/Dialect/Tosa/canonicalize.mlir` by adding `#sparse_tensor.encoding` to the input tensor type (and removing the unused `dilation` attribute).

## Expected behaviour

`MaxPool2dIsNoOp` should not replace `tosa.max_pool2d` with its operand when `input.getType() != output.getType()`. The input passes `tosa-attach-target{profiles=pro_fp},tosa-validate`, and when the `canonicalize` passes are removed from `--tosa-to-linalg-pipeline`, the remaining pipeline lowers it cleanly to `linalg.pooling_nhwc_max`. Changing only the spatial size from `1x1` to `2x2` (keeping the exact same differing encodings) also passes both `--canonicalize` and `--tosa-to-linalg-pipeline`.

## Actual behaviour

Both commands fail verification after `canonicalize`:

```
error: type of return operand 0 ('tensor<10x1x1x3xf32, #sparse_tensor.encoding<{ map = (d0, d1, d2, d3) -> (d0 : dense, d1 : dense, d2 : dense, d3 : compressed) }>>') doesn't match function result type ('tensor<10x1x1x3xf32>') in function @max_pool2d_is_noop
```

The reverse direction (dense input, `#sparse` result) and an arbitrary string tensor encoding (`"enc"`) fail in the same way.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `MaxPool2dIsNoOp`, `tosa.max_pool2d canonicalize encoding`, `tosa max_pool2d "type mismatch" OR "return operand" OR encoding`, `tosa canonicalize encoding`, and `tosa max_pool2d sparse OR encoding` on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`MaxPool2dIsNoOp::matchAndRewrite` checks `input.getType() == output.getType()` in its first branch (unit kernel/stride, zero pad, `PROPAGATE` NaN mode), so the reproducer skips that branch. It then falls through to the 1x1-spatial branch, which checks only static shapes and spatial dimensions equal to 1 before calling `rewriter.replaceOp(op, input)` without verifying that the input and output types match:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Tosa/IR/TosaCanonicalizations.cpp#L334-L359

Adjacent `AvgPool2dIsNoOp` rejects `op.getInput().getType() != op.getOutput().getType()` up front.

**Possible fix direction (not tried):**

Reject the rewrite when `input.getType() != output.getType()` at the start of `MaxPool2dIsNoOp::matchAndRewrite` (before either replacement branch).

</details>
