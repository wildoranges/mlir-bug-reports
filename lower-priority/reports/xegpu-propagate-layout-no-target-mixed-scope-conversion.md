> Draft, not filed. I do not plan to file it unless someone asks. F475.
> Lower because it needs a module without a target, and `--gpu-lower-to-xevm-pipeline` always attaches one. The input is an upstream test function, but the test attaches a target first.
> That the pass skips ops when there is no target is intended (PR #183912). The report is only about the invalid op that it writes afterwards.

# [fuzzer-found][mlir][xegpu] xegpu-propagate-layout creates an invalid xegpu.convert_layout when no target is attached

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`load.mlir`:
```mlir
gpu.module @test {
  gpu.func @load_inst_data_reuses_consumer_grid(%src: memref<64x64xf16>, %dst: memref<64x64xf16>) kernel {
    %srcd = xegpu.create_nd_tdesc %src : memref<64x64xf16> -> !xegpu.tensor_desc<64x64xf16>
    %dstd = xegpu.create_nd_tdesc %dst : memref<64x64xf16> -> !xegpu.tensor_desc<64x64xf16>
    %v = xegpu.load_nd %srcd[0, 0] <{layout = #xegpu.layout<inst_data = [8, 32], lane_layout = [1, 16], lane_data = [1, 2]>}>
      : !xegpu.tensor_desc<64x64xf16> -> vector<64x64xf16>
    xegpu.store_nd %v, %dstd[0, 0] <{layout = #xegpu.layout<sg_layout = [8, 1], sg_data = [8, 64]>}>
      : vector<64x64xf16>, !xegpu.tensor_desc<64x64xf16>
    gpu.return
  }
}
```

Command:
```console
$ mlir-opt load.mlir --xegpu-propagate-layout="layout-kind=subgroup"
```

This is `@load_inst_data_reuses_consumer_grid` of `mlir/test/Dialect/XeGPU/propagate-layout-subgroup.mlir`, unmodified, in a `gpu.module` of its own. The test attaches a target first (`-xevm-attach-target='chip=cri'`); the command above does not.

## Expected behaviour

An error that says that no target is attached, or the IR with the layouts as the user wrote them.

## Actual behaviour

```
load.mlir:7:5: error: 'xegpu.convert_layout' op expected input layout and target layout be WgLayout or SgLayout at the same time.
load.mlir:7:5: note: see current operation: %3 = "xegpu.convert_layout"(%2) <{input_layout = #xegpu.layout<inst_data = [8, 32], lane_layout = [1, 16], lane_data = [1, 2]>, target_layout = #xegpu.layout<sg_layout = [8, 1], sg_data = [8, 64]>}> : (vector<64x64xf16>) -> vector<64x64xf16>
```

The result is the same with `layout-kind=inst` and `layout-kind=lane`. With `--xevm-attach-target="chip=cri"` before it, the command succeeds.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `visitDpasMxOp`, `xegpu-propagate-layout dpas_mx`, `"expected input layout and target layout be WgLayout or SgLayout at the same time"`, `xegpu propagate layout convert_layout invalid without target chip` on 2026-12-28; no report of this bug found.
- PR #183912 (merged 2026-03-03) made the pass skip ops when there is no target, where it had reached `llvm_unreachable` before. It does not mention the conflict resolution.
- PR #253090 (merged 2026-12-22) added the test function and the support for partial layouts.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observations:**

Without a target, the visitor of each op returns early, and the layouts stay as they were written. The pass then still resolves conflicts between them. This code creates the conversion without a check that both layouts are workgroup-level or both subgroup-level:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/Transforms/XeGPUPropagateLayout.cpp#L1780-L1784

The verifier of `xegpu.convert_layout` requires it:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/IR/XeGPUOps.cpp#L842-L853

If both ops have an `sg_layout`, the same code creates a valid conversion, also without a target.

**Possible fix direction (not tried):**

Report an error when the two layouts have different scopes, or when no target is attached.

</details>
