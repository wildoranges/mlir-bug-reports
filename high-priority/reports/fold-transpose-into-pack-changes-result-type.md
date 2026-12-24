> **Draft note (delete before filing).** F245, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 1: whole `iree-compile` fails. New compared with the first finding, which ran only the IREE pass.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][linalg] FoldProducerPackWithConsumerLinalgTransposeOp replaces linalg.transpose by a linalg.pack of a different type (invalid IR; iree-compile fails on a valid program)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux
- IREE runs: `d7527a5cff72` (assertions on), whose bundled llvm-project (`d894eac409`) has the same code as the commit above

## Reproducer

`repro.mlir` is `@linalg.pack_linalg_transpose_fold_dynamic_outer_and_tile_dims` of `mlir/test/Dialect/Tensor/fold-into-pack-and-unpack.mlir` without its final `tensor.cast`:
```mlir
func.func @linalg.pack_linalg_transpose_fold_dynamic_outer_and_tile_dims(%arg0: tensor<56x?x?x128xf32>) -> tensor<12x4x56x9x32x8x2xf32> {
  %0 = tensor.empty() : tensor<56x9x12x4x8x2x32xf32>
  %pack = linalg.pack %arg0
    inner_dims_pos = [1, 2, 3]
    inner_tiles = [8, 2, 32]
    into %0 : tensor<56x?x?x128xf32> -> tensor<56x9x12x4x8x2x32xf32>

  %1 = tensor.empty() : tensor<12x4x56x9x32x8x2xf32>
  %transposed = linalg.transpose
    ins(%pack : tensor<56x9x12x4x8x2x32xf32>)
    outs(%1 : tensor<12x4x56x9x32x8x2xf32>)
    permutation = [2, 3, 0, 1, 6, 4, 5]

  return %transposed : tensor<12x4x56x9x32x8x2xf32>
}
```

Commands:
```console
$ mlir-opt repro.mlir -test-linalg-transform-patterns=test-fold-into-pack-and-unpack
$ iree-compile --output-format=vm-bytecode --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=generic repro.mlir -o repro.vmfb
```

Upstream, the pattern is reachable through this test pass and through `transform.apply_patterns.tensor.fold_into_pack_and_unpack`. IREE uses it in production, in `iree-dispatch-creation-fusion-preprocessing`.

I ran the commands shown here and below on the commit above.

## Expected behaviour

The fold should keep the type of the `linalg.transpose` it replaces, for example with a `tensor.cast`.

## Actual behaviour

```console
$ mlir-opt repro.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt repro.mlir -test-linalg-transform-patterns=test-fold-into-pack-and-unpack
repro.mlir:14:3: error: type of return operand 0 ('tensor<?x4x56x?x32x8x2xf32>') doesn't match function result type ('tensor<12x4x56x9x32x8x2xf32>') in function @linalg.pack_linalg_transpose_fold_dynamic_outer_and_tile_dims
```

`--canonicalize` before the fold does not help. In IREE the whole compilation fails, in `FusionPreprocessingPass`; with the upstream test's final `tensor.cast` it compiles:

```console
$ iree-compile --output-format=vm-bytecode --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=generic repro.mlir -o repro.vmfb
repro.mlir:9:17: error: 'iree_tensor_ext.compute_barrier.end' op value set has 2 dynamic dimensions but only 0 dimension values are attached
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `FoldProducerPackWithConsumerLinalgTransposeOp`, `linalg.pack linalg.transpose fold`, `fold_into_pack_and_unpack`, `pack transpose fold dynamic` on 2026-12-22; no report of this bug found.
- The pattern was added by PR #74206. The upstream tests end in a `tensor.cast` to a dynamic type, which hides the change of type.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The new `linalg.pack` takes its type from `createDestinationTensor`, which derives it from the source. A dimension that is dynamic in the source is dynamic in the new result, whatever the transpose says:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Linalg/Transforms/PackAndUnpackPatterns.cpp#L436-L442

`FoldConsumerPackWithProducerLinalgTransposeOp` in the same file builds its result in the same way; I have not run it.

**Possible fix direction (hypothesis):**

Cast the result when the types differ.

</details>
