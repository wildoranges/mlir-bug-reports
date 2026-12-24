> **Draft note (delete before filing).** F257, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority conditions 2 (unmodified upstream test, silently wrong, executed) and 3 (IREE production pass, new compared with the first finding).
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][vector][gpu] WarpOpInsertScalar and WarpOpExtractScalar round the lane id up instead of down (a scalar vector.insert/extract goes to the next lane)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux
- IREE runs: `d7527a5cff72` (assertions on), whose bundled llvm-project (`d894eac409`) has the same code as the commit above

## Reproducer

`repro.mlir` is the upstream test `@vector_insert_1d` (static position) of `mlir/test/Dialect/Vector/vector-warp-distribute.mlir`, unchanged:
```mlir
func.func @vector_insert_1d(%laneid: index) -> (vector<3xf32>) {
  %r = gpu.warp_execute_on_lane_0(%laneid)[32] -> (vector<3xf32>) {
    %0 = "test.some_def"() : () -> (vector<96xf32>)
    %f = "test.another_def"() : () -> (f32)
    %1 = vector.insert %f, %0[76] : f32 into vector<96xf32>
    gpu.yield %1 : vector<96xf32>
  }
  return %r : vector<3xf32>
}
```

Command (a RUN line of that test; `test.some_def` is not registered, as in the test file):
```console
$ mlir-opt repro.mlir --allow-unregistered-dialect --test-vector-warp-distribute=propagate-distribution --canonicalize
```

`replace.mlir` does both an extract and an insert through the same patterns in IREE's `iree-codegen-vector-reduction-to-gpu`:
```mlir
#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>, #hal.pipeline.binding<storage_buffer>]>
#info = #iree_codegen.translation_info<pipeline = #iree_codegen.no_pipeline workgroup_size = [32, 1, 1] subgroup_size = 32>
func.func @replace_one() attributes {translation_info = #info} {
  %c0 = arith.constant 0 : index
  %cst = arith.constant 0.0 : f32
  %src = hal.interface.binding.subspan layout(#layout) binding(0) alignment(64) offset(%c0) : memref<96xf32>
  %dst = hal.interface.binding.subspan layout(#layout) binding(1) alignment(64) offset(%c0) : memref<96xf32>
  %v = vector.transfer_read %src[%c0], %cst {in_bounds = [true]} : memref<96xf32>, vector<96xf32>
  %e = vector.extract %v[40] : f32 from vector<96xf32>
  %w = vector.insert %e, %v[76] : f32 into vector<96xf32>
  vector.transfer_write %w, %dst[%c0] {in_bounds = [true]} : vector<96xf32>, memref<96xf32>
  return
}
```

I ran the commands shown here and below on the commit above.

## Expected behaviour

`vector<96xf32>` is split over 32 lanes, 3 elements each, and `gpu.warp_execute_on_lane_0` gives lane `l` the elements `3l` to `3l + 2`. Element 76 is in lane 25 (76 floordiv 3), at index 1.

## Actual behaviour

Lane 26 inserts instead, at index 1, which is element 79:

```console
$ mlir-opt repro.mlir --allow-unregistered-dialect --test-vector-warp-distribute=propagate-distribution --canonicalize
# (excerpt of the output)
  func.func @vector_insert_1d(%arg0: index) -> vector<3xf32> {
    %c26 = arith.constant 26 : index
    %1 = arith.cmpi eq, %arg0, %c26 : index
      %3 = vector.insert %0#1, %0#0 [1] : f32 into vector<3xf32>
```

I ran the distributed function on the CPU for every position and every lane (position as an argument, `test.some_def` replaced by constants): 32 of the 96 positions are inserted correctly, 62 go to another element, and 94 and 95 are not inserted at all, because the computed lane 32 does not exist. With one element per lane, all 96 are right.

In IREE's pass, `vector.extract` of element 40 asks lane 14 (it is in lane 13), and the insert at 76 again happens in lane 26:

```console
$ iree-opt replace.mlir --iree-gpu-test-target=gfx942 --pass-pipeline='builtin.module(func.func(iree-codegen-vector-reduction-to-gpu, cse))'
# (excerpt of the output)
    %c26 = arith.constant 26 : index
    %c14_i32 = arith.constant 14 : i32
    %shuffleResult, %valid = gpu.shuffle idx %4, %c14_i32, %c32_i32 : f32
    %5 = arith.cmpi eq, %thread_id_x, %c26 : index
      %8 = vector.insert %shuffleResult, %3 [1] : f32 into vector<3xf32>
```

The upstream tests expect the wrong lanes (`ceildiv 3` in lines 1185 and 1420, lane 26 in line 1486). `@vector_insert_2d_distr_pos` in the same file rounds down.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `WarpOpInsertScalar`, `WarpOpExtractScalar`, `vector.extract warp distribution lane`, `warp op insert extract distribution ceildiv` on 2026-12-22; no report of this bug found.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

Both patterns say `pos / elementsPerLane` in the comment and compute `ceilDiv`:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/VectorDistribute.cpp#L1701-L1705

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/VectorDistribute.cpp#L1789-L1794

The two only agree when the position is a multiple of the number of elements per lane. `WarpOpInsert`, which inserts whole vectors, divides with rounding down:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/VectorDistribute.cpp#L1907-L1910

**Possible fix direction (hypothesis):**

Use `floorDiv` in both places and update the three expectations in the test.

</details>
