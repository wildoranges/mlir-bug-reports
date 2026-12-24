> **Draft note (delete before filing).** F267, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High: an IREE production pass writes the wrong size, visible in its output, and the static half of the same bug was fixed upstream (PR #149426). A full `iree-compile` does not get there: seven programs with a dynamic `linalg.pack` compiled with IREE for the CPU give the right values. In upstream, only a test transform op reaches this code.
> The open PR #245193 ("Fuse pack consumers across full dynamic dimensions", 2026-11-23) changes the faulty line: it reads the size from the permuted dimension (read on 2026-12-23, not applied). It is by someone else, has no review, and its description does not call this a bug: it wants to fuse more cases. Run the reproducer with it before filing; if it is fixed, comment there instead. "Related issues" below names it.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][linalg] Fusing linalg.pack with outer_dims_perm as a consumer takes the size of a dynamic outer dimension from the wrong dimension

## LLVM version and environment

- Commit: `4c1d8c919dca9542fa703245445f8c8523a44d61` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`pack.mlir` is `@fuse_perfect_tiling_pack_consumer_with_outer_dims_perm` from `mlir/test/Interfaces/TilingInterface/tile-and-fuse-consumer.mlir`, with a dynamic second dimension of the destination (`tensor<2x?x16x1xf32>` instead of `tensor<2x64x16x1xf32>`):
```mlir
func.func @fuse_perfect_tiling_pack_consumer_with_outer_dims_perm(%arg0: tensor<64x32xf32>, %arg1: tensor<64x32xf32>, %arg2: tensor<2x?x16x1xf32>) -> tensor<2x?x16x1xf32> {
  %0 = scf.forall (%arg3) = (0) to (32) step (16) shared_outs(%arg4 = %arg1) -> (tensor<64x32xf32>) {
    %src = tensor.extract_slice %arg0[0, %arg3] [64, 16] [1, 1] : tensor<64x32xf32> to tensor<64x16xf32>
    %dest = tensor.extract_slice %arg4[0, %arg3] [64, 16] [1, 1] : tensor<64x32xf32> to tensor<64x16xf32>
    %1 = linalg.elementwise <exp> ins(%src : tensor<64x16xf32>) outs(%dest : tensor<64x16xf32>) -> tensor<64x16xf32>
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %1 into %arg4[0, %arg3] [64, 16] [1, 1] : tensor<64x16xf32> into tensor<64x32xf32>
    }
  }
  %pack = linalg.pack %0 outer_dims_perm = [1, 0] inner_dims_pos = [1, 0] inner_tiles = [16, 1] into %arg2 : tensor<64x32xf32> -> tensor<2x?x16x1xf32>
  return %pack : tensor<2x?x16x1xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["linalg.pack"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    %1 = transform.structured.match ops{["scf.forall"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    %fused_consumer, %new_loop = transform.test.fuse_consumer %0 into(%1) : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
}
```

Commands:
```console
$ mlir-opt pack.mlir --transform-interpreter --cse
$ mlir-opt pack.mlir --transform-interpreter --cse --canonicalize
```

I ran the commands shown here and below on the commit above.

## Expected behaviour

The slice of the destination has the size of dimension 1 of the destination in dimension 1 (64 at run time). The original test gives `[1, 64, 16, 1]`.

## Actual behaviour

It has the size of dimension 0:

```console
$ mlir-opt pack.mlir --transform-interpreter --cse
# (excerpt of the output)
      %c2 = arith.constant 2 : index
      %extracted_slice_1 = tensor.extract_slice %arg5[%2, 0, 0, 0] [1, %c2, 16, 1] [1, 1, 1, 1] : tensor<2x?x16x1xf32> to tensor<1x?x16x1xf32>
$ mlir-opt pack.mlir --transform-interpreter --cse --canonicalize
pack.mlir:11:11: error: expected 'tensor<1x64x16x1xf32>' for the packed domain value, got 'tensor<1x2x16x1xf32>'
```

The error only appears because the wrong size is a constant here. When dimension 0 of the destination is dynamic too, nothing is reported.

The unmodified upstream test `@fuse_pack_consumer_transposed_outer` (`mlir/test/Dialect/Linalg/scalable-pack-consumer-fusion.mlir`) has the same error: the size of dimension 0 is taken from dimension 1. The two dimensions happen to have the same size there, and the test only checks the types.

IREE calls the same function. Its pass `iree-codegen-tile-and-distribute-to-workgroups-using-forall-op` gives the same wrong slice for a `linalg.generic` followed by this `linalg.pack` (IREE `d7527a5cff72`, run on its own; I found no complete program that gets there).

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `getIterationDomainTileFromOperandTiles`, `linalg.pack outer_dims_perm consumer fusion`, `tileAndFuseConsumer pack` on 2026-12-22; no report of this bug found. A comparison of the open PRs by the files they change, on 2026-12-23, found the next one.
- PR #245193 (open since 2026-11-23, "Fuse pack consumers across full dynamic dimensions") changes the line named below: it reads the size of the destination from the dimension that `outer_dims_perm` maps to, which is the fix that I would propose. Its aim is another one, to fuse packs along a full dynamic dimension, and its tests do not have this input. I read the change; I did not run it.
- PR #149426 (2025-07) handled `outer_dims_perm` for static sizes in this function.
- Different cause: #236885 (`tileAndFuseConsumer` computes only diagonal tiles, open).

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The loop runs over the dimensions of the source. The static size comes from `outerShapeWithoutTranspose`, which is in the order of the source. The dynamic size is read from the destination, which is permuted:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/Linalg/Transforms/TilingInterfaceImpl.cpp#L1407-L1418

**Possible fix direction (hypothesis):**

Read the dimension of the destination that `outer_dims_perm` maps `dim` to.

</details>
