> **Draft note (delete before filing).** F247, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority conditions 2 (unmodified upstream test, silently wrong, executed) and 3 (IREE production pass). The IREE run is new compared with the first finding.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][gpu][vector] WarpDistributionPattern::delinearizeLaneId divides the lane id twice (3-D vector.transfer_read and create_mask are distributed to the wrong lanes)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux
- IREE runs: `d7527a5cff72` (assertions on), whose bundled llvm-project (`d894eac409`) has the same code as the commit above

## Reproducer

`repro.mlir` is the upstream test `@warp_propagate_read_3d` of `mlir/test/Dialect/Vector/vector-warp-distribute.mlir`, unchanged:
```mlir
func.func @warp_propagate_read_3d(%laneid: index, %src: memref<32x4x32xf32>) -> vector<1x1x4xf32> {
  %c0 = arith.constant 0 : index
  %cst = arith.constant 0.000000e+00 : f32
  %r = gpu.warp_execute_on_lane_0(%laneid)[1024] -> (vector<1x1x4xf32>) {
    %2 = vector.transfer_read %src[%c0, %c0, %c0], %cst : memref<32x4x32xf32>, vector<32x4x32xf32>
    gpu.yield %2 : vector<32x4x32xf32>
  }
  return %r : vector<1x1x4xf32>
}
```

Command (a RUN line of that test):
```console
$ mlir-opt repro.mlir --test-vector-warp-distribute=propagate-distribution --canonicalize
```

`copy.mlir` copies a buffer through the same patterns in IREE's `iree-codegen-vector-reduction-to-gpu`, which IREE runs in its SPIR-V code generation for subgroup reductions:
```mlir
#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>]>
#info = #iree_codegen.translation_info<pipeline = #iree_codegen.no_pipeline workgroup_size = [1024, 1, 1] subgroup_size = 32>
func.func @copy_3d() attributes {translation_info = #info} {
  %c0 = arith.constant 0 : index
  %cst = arith.constant 0.0 : f32
  %src = hal.interface.binding.subspan layout(#layout) binding(0) alignment(64) offset(%c0) : memref<32x4x32xf32>
  %dst = hal.interface.binding.subspan layout(#layout) binding(1) alignment(64) offset(%c0) : memref<32x4x32xf32>
  %v = vector.transfer_read %src[%c0, %c0, %c0], %cst {in_bounds = [true, true, true]} : memref<32x4x32xf32>, vector<32x4x32xf32>
  vector.transfer_write %v, %dst[%c0, %c0, %c0] {in_bounds = [true, true, true]} : vector<32x4x32xf32>, memref<32x4x32xf32>
  return
}
```

I ran the commands shown here and below on the commit above.

## Expected behaviour

1024 lanes share `vector<32x4x32xf32>`, each gets `vector<1x1x4xf32>`, and 1024 = 32 * 4 * 8. The outermost index should be `lane floordiv 32`, so that every lane reads its own block.

## Actual behaviour

The outermost index is `(lane floordiv 8) floordiv 32`, that is `lane floordiv 256`, which only takes the values 0 to 3:

```console
$ mlir-opt repro.mlir --test-vector-warp-distribute=propagate-distribution --canonicalize
# (excerpt of the output)
#map = affine_map<()[s0] -> ((s0 floordiv 8) floordiv 32)>
```

I ran the distributed function once per lane on the CPU and counted how often each of the 4096 elements was read: 3584 elements were never read, and 512 were read 8 times each. For a control with 128 lanes that only distributes two dimensions, every element was read once.

The IREE output shows the contradiction directly. The read uses the wrong lane index, while the write is distributed by other code (`affine.delinearize_index`) and is right, so the copy writes wrong data:

```console
$ iree-opt copy.mlir --iree-gpu-test-target=gfx942 --pass-pipeline='builtin.module(func.func(iree-codegen-vector-reduction-to-gpu, cse))'
# (excerpt of the output)
#map = affine_map<()[s0, s1] -> (s1 + (s0 floordiv 8) floordiv 32)>
    %2 = affine.apply #map()[%thread_id_x, %c0]
    %5 = vector.transfer_read %0[%2, %3, %4], %cst {in_bounds = [true, true, true]} : memref<32x4x32xf32>, vector<1x1x4xf32>
    %6:3 = affine.delinearize_index %thread_id_x into (32, 4, 8) : index, index, index
    vector.transfer_write %5, %1[%6#0, %6#1, %7] {in_bounds = [true, true, true]} : vector<1x1x4xf32>, memref<32x4x32xf32>
```

The upstream test expects the wrong map (`[[$ID2MAP]]`, line 1262). `@warp_propagate_shape_cast_rank_extending` in the same file has the same types and lane count, and its expected output reads from element `lane * 4` of the flattened vector, which is row `lane floordiv 32`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `delinearizeLaneId`, `warp_execute_on_lane_0 transfer_read distribution`, `warp_execute_on_lane_0 wrong result`, `distribution lane id multi-dimensional` on 2026-12-22; no report of this bug found.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The loop divides `laneId` by `usedThreads`, the product of all sizes so far, although `laneId` was already divided in the previous iteration:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/GPU/Utils/DistributionUtils.cpp#L133-L145

It goes wrong when at least one dimension lies between the outermost and the innermost distributed dimension. Users: `vector.transfer_read` and `vector.create_mask`/`vector.constant_mask` distribution in `VectorDistribute.cpp`.

**Possible fix direction (hypothesis):**

Divide by `sizes[i]` instead of `usedThreads`, and update the expected map in the test.

</details>
