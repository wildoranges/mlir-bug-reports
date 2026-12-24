> **Draft note (delete before filing).** F281, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 1: a complete upstream pipeline asserts on unmodified upstream tests, and an upstream pass writes the layout that the next one does not accept. Against it: only with `xegpu-op-level=subgroup`, which is not the default; all inputs are unit tests; and a comment in the layout propagation (`XeGPULayoutImpl.cpp`, "A matrix/gather load reads one contiguous span per lane") can be read as an unwritten rule.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][xegpu] xegpu-sg-to-lane-distribute asserts on load_matrix/store_matrix with several distribution units per lane, a layout that xegpu-propagate-layout creates (gpu-lower-to-xevm-pipeline aborts at the subgroup level)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`matrix.mlir`:
```mlir
gpu.module @test{
  func.func @load_store_matrix(%arg0: !xegpu.mem_desc<64x128xf32>, %arg1: i1) {
    %c0 = arith.constant 0 : index
    scf.if %arg1 {
      %0 = xegpu.load_matrix %arg0[%c0, %c0] : !xegpu.mem_desc<64x128xf32>, index, index -> vector<2x1xf32>
      xegpu.store_matrix %0, %arg0[%c0, %c0] : vector<2x1xf32>, !xegpu.mem_desc<64x128xf32>, index, index
    }
    return
  }
}
```

Commands:
```console
$ mlir-opt matrix.mlir --xevm-attach-target=chip=cri --xegpu-propagate-layout=layout-kind=lane --xegpu-sg-to-lane-distribute
$ mlir-opt matrix.mlir --gpu-lower-to-xevm-pipeline="xegpu-op-level=subgroup zebin-chip=cri binary-format=skip"
```

This is `@load_store_matrix` of `mlir/test/Dialect/XeGPU/propagate-layout.mlir`, unmodified.

`vector.mlir` has no XeGPU ops and no layout. It is `@load_2D_vector_addrspace3` of `mlir/test/Conversion/VectorToXeGPU/transfer-read-to-xegpu.mlir`, unmodified:
```mlir
gpu.module @xevm_module {
gpu.func @load_2D_vector_addrspace3(%source: memref<16x32xf32, 3>,
    %offset: index) -> vector<8x16xf32> {
  %c0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %source[%offset, %offset], %c0
    {in_bounds = [true, true]} : memref<16x32xf32, 3>, vector<8x16xf32>
  gpu.return %0 : vector<8x16xf32>
}

}
```

```console
$ mlir-opt vector.mlir --gpu-lower-to-xevm-pipeline="xegpu-op-level=subgroup enable-vector-to-xegpu=true zebin-chip=cri binary-format=skip"
```

I ran these commands on the commit above. `zebin-chip=pvc` gives the same.

## Expected behaviour

Each lane reads and writes all of its units, or the pass reports that this is not supported.

## Actual behaviour

All three commands abort:

```
computeDistributedCoordsForMatrixOp(...): Assertion `maybeCoords.value().size() == 1 && "Expected one set of distributed offsets"' failed.
```

The layout comes from the propagation. For the first input it is

```mlir
%0 = xegpu.load_matrix %arg0[%c0, %c0] <{layout = #xegpu.layout<lane_layout = [1, 1], lane_data = [1, 1]>}> : !xegpu.mem_desc<64x128xf32>, index, index -> vector<2x1xf32>
```

so the lane has two units of `lane_data`. For the second one it is `lane_layout = [1, 16], lane_data = [1, 1]` on a `vector<8x16xf32>`, eight units per lane. The CHECK lines of `propagate-layout.mlir` expect such layouts.

If `--xegpu-propagate-layout=layout-kind=inst --xegpu-blocking --cse` run before the lane-level propagation, all these inputs pass, because every lane then has one unit. The pipeline does not do that at the subgroup level. At the default workgroup level I did not see the assertion.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `Expected one set of distributed offsets`, `computeDistributedCoordsForMatrixOp`, `xegpu store_matrix lane`, `XeGPUSgToLaneDistribute` on 2026-12-23; no report of this bug found.
- The assertion was added with the distribution of these ops in PR #183179.
- Same class: #252190 (open), an assertion in the layout propagation for an unsupported `vector.reduction`.
- PR #201688 (open) distributes gather and scatter by `lane_data`; it does not change these two ops.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`computeDistributedCoords` returns one set of coordinates for each unit of the lane. The helper for the matrix ops asserts that there is only one:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/XeGPU/Transforms/XeGPUSgToLaneDistribute.cpp#L742-L762

The payload type of the same patterns comes from `getDistVecTypeBasedOnLaneLayout` and covers all units. The description of the layout attribute allows several units per lane: "Processing the entire tensor may require one or more distribution units per hardware instruction". Other patterns in this file, such as the one for constants, loop over all sets.

Without assertions the code would use the coordinates of the first unit for the whole payload. That is right only if the units are adjacent. I read this from the code and did not run it.

**Possible fix direction:**

Return no coordinates if there is more than one set. The callers already report that case. As a local experiment I did this: the commands then fail with "failed to legalize operation", and the tests in `Dialect/{Arith,Linalg,SparseTensor,Tensor,Tosa,XeGPU}` and `Conversion` still pass. Reading and writing unit by unit would be the complete fix.

</details>
