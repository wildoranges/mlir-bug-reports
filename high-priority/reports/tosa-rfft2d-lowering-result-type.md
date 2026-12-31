> **Draft note (delete before filing).** Draft, not filed. F415, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 1: `iree-compile` (IREE `d7527a5cff72`) fails on a valid program.
> Against it: a clean error; the input is a changed upstream test; the default `--tosa-to-linalg-pipeline` rejects dynamic shapes before this pass. For `tosa.reduce_*` upstream chose to reject the conversion (PR #245037).
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][tosa] tosa-to-linalg creates an invalid linalg.generic for tosa.rfft2d when the input and the result differ in which dimensions are dynamic

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`rfft2d.mlir`:
```mlir
func.func @test_rfft2d(%arg0: tensor<?x8x16xf32>) -> (tensor<13x8x9xf32>, tensor<13x8x9xf32>) {
  %0, %1 = tosa.rfft2d %arg0 : (tensor<?x8x16xf32>) -> (tensor<13x8x9xf32>, tensor<13x8x9xf32>)
  return %0, %1 : tensor<13x8x9xf32>, tensor<13x8x9xf32>
}
```

Command:
```console
$ mlir-opt rfft2d.mlir --pass-pipeline='builtin.module(func.func(tosa-to-linalg))'
```

This is `@test_rfft2d` of `mlir/test/Dialect/Tosa/ops.mlir`. I only changed the batch dimension of the input from `13` to `?`.

A whole compile with IREE `d7527a5cff72` stops with the same error:

```console
$ iree-compile rfft2d.mlir --iree-input-type=tosa --iree-hal-target-backends=llvm-cpu -o /dev/null
```

The opposite case fails in the same way: `@test_static_rfft2d` of `mlir/test/Dialect/Tosa/tosa-infer-shapes.mlir`, unmodified, where the input is `tensor<5x2x8xf32>` and the results are `tensor<?x?x?xf32>`. That test does not run this pass.

## Expected behaviour

Valid IR, for example a `linalg.generic` on `tensor<?x8x9xf32>` and a `tensor.cast` of each result to `tensor<13x8x9xf32>`. Or a clean `failed to legalize operation`. The verifier of `tosa.rfft2d` accepts the op, because a dynamic and a static batch dimension are compatible. The other dimensions satisfy its checks: the height and the width of the input are powers of two, and the width of the results is 16 / 2 + 1 = 9.

With `tensor<?x8x9xf32>` as the result type the same command succeeds.

## Actual behaviour

```
rfft2d.mlir:2:12: error: 'linalg.generic' op expected type of operand #1 ('tensor<?x8x9xf32>') to match type of corresponding result ('tensor<13x8x9xf32>')
  %0, %1 = tosa.rfft2d %arg0 : (tensor<?x8x16xf32>) -> (tensor<13x8x9xf32>, tensor<13x8x9xf32>)
           ^
```

`--tosa-infer-shapes` in front of the pass helps in the opposite case, but not for `rfft2d.mlir`. `--tosa-to-linalg-pipeline=validation=false` gives the same error. The default `--tosa-to-linalg-pipeline` rejects the op before this pass, because dynamic shapes are not allowed for TOSA 1.0.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the high-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/high-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `RFFT2dConverter`, `tosa rfft2d dynamic`, `"tosa.rfft2d" linalg.generic`, `tosa-to-linalg rfft2d static result dynamic input`, `"rfft2d" "to match type of corresponding result"`, `tosa rfft2d crash`, `RFFT2dConverter getResultTypes` on 2026-12-28; no report of this bug found.
- #254412 (open) is the same kind of bug in the lowering of `tosa.gather`.
- PR #245037 (merged 2026-12-28) rejects `tosa.reduce_*` when the declared result type differs from the inferred one. It does not touch `tosa.rfft2d`.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`RFFT2dConverter` computes the type of the two init tensors from the input:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp#L3294-L3296

but gives the `linalg.generic` the declared result types:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp#L3405-L3407

`FFT2dConverter` does the same with the type of `input_real`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp#L3544-L3546

I ran it with `tensor<1x?x8xf32>` as `input_real` and `tensor<1x4x8xf32>` everywhere else. It gives the same error.

**Possible fix direction (hypothesis, not compiled):**

Create the `linalg.generic` with the types of its init tensors and add a `tensor.cast` if the declared type is different, or return `notifyMatchFailure` in that case.

</details>
