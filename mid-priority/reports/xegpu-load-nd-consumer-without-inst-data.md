> **Draft note (delete before filing).** F282, mid priority. Not filed. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: the default `--gpu-lower-to-xevm-pipeline` aborts on an unmodified upstream test function, but that test runs only `--xegpu-wg-to-sg-distribute`, and nothing was found that writes an `xegpu.convert_layout` without `inst_data`; the integration tests always give it. In the example the result of the `convert_layout` is unused.
> PR #253090 ("Complete partial layouts for DPAS and load_nd", merged 2026-12-22) does not fix it; say so, because the title suggests it. Its state of 2026-12-22 (`77e835ce9073`) was applied to the commit below before the merge; the input gives the same assertion. One more change went in after that, to the check of the order; on `main` after the merge (`fec6b12494ea`) the function still reads `inst_data` without a check (read, not run).
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][xegpu] xegpu-propagate-layout asserts when the consumer of xegpu.load_nd has a layout without inst_data (the default gpu-lower-to-xevm-pipeline aborts)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`broadcast.mlir`:
```mlir
gpu.module @m {
  gpu.func @broadcast_dim0(%src: memref<1x128xf32>) {
    %tdesc = xegpu.create_nd_tdesc %src : memref<1x128xf32>
      -> !xegpu.tensor_desc<1x128xf32>
    %load =  xegpu.load_nd %tdesc[0, 0] <{layout = #xegpu.layout<sg_layout = [1, 4], sg_data = [1, 32], lane_layout = [1, 16], lane_data = [1, 1]>}>
      : !xegpu.tensor_desc<1x128xf32>
      -> vector<1x128xf32>
    %broadcast = vector.broadcast %load
      : vector<1x128xf32> to vector<32x128xf32>
    %anchor = xegpu.convert_layout %broadcast
      <{
        target_layout = #xegpu.layout<sg_layout = [1, 4], sg_data = [32, 32], lane_layout = [1, 16], lane_data = [1, 1]>
      }> : vector<32x128xf32>
    gpu.return
  }
}
```

Command:
```console
$ mlir-opt broadcast.mlir --gpu-lower-to-xevm-pipeline="zebin-chip=pvc binary-format=skip"
```

This is `@broadcast_dim0` of `mlir/test/Dialect/XeGPU/xegpu-wg-to-sg.mlir`, unmodified, in a `gpu.module` of its own. The test runs only `--xegpu-wg-to-sg-distribute`; the whole pipeline is my addition. I ran the command on the commit above.

## Expected behaviour

The pass chooses `inst_data` itself, as it does for a `load_nd` or `store_nd` without it. The description of the layout attribute says that `inst_data` is optional and what an empty one means: "the data size per instruction is [...] equivalent to tensor shape for subgroup-level programming".

## Actual behaviour

```
SmallVector.h:309: reference llvm::SmallVectorTemplateCommon<long>::operator[](size_type) [T = long]: Assertion `idx < size()' failed.
```

The stack has `mlir::xegpu::setupLoadNdAnchorLayout` and `LayoutPropagation::visitLoadNdOp`. It happens in the second layout propagation of the pipeline (`layout-kind=inst`), where the consumer is

```mlir
%7 = xegpu.convert_layout %6 <{input_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>, target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>}> : vector<32x32xf32>
```

The three files `xegpu-wg-to-sg*.mlir` have 13 functions with a `load_nd`, a `convert_layout` and no `inst_data`. All of them fail like this. Functions with a `store_nd` or a `prefetch_nd` and the same kind of layout pass. (I counted these on `a3d2ef164f1e`, 2026-12-12.)

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `setupLoadNdAnchorLayout`, `xegpu convert_layout inst_data`, `xegpu partial layouts` on 2026-12-23; no report of this bug found.
- PR #253090 (merged 2026-12-22, after the commit above) completes partial layouts of `dpas` and `load_nd`, but it does not fix this. I applied its state of 2026-12-22 (`77e835ce9073`), one change short of the merged one, to the commit above; this input still asserts. In the merged version the lines that read `inst_data` are the same; I read them, I did not run them.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`setupLoadNdAnchorLayout` checks that the layout of the consumer has `lane_layout` and `lane_data`. It does not check `inst_data` and reads two of its elements:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/XeGPU/Transforms/XeGPULayoutImpl.cpp#L2060-L2125

`visitConvertLayoutOp` hands the layout of the `convert_layout` on without completing `inst_data`.

**Possible fix direction:**

Use the defaults that the function already has when the consumer gives no usable `inst_data`, or take the shape of the data, as the description of the attribute says. As a local experiment I did the second. The pipeline then succeeds, and the tests in `Dialect/{Arith,Linalg,SparseTensor,Tensor,Tosa,XeGPU}` and `Conversion` still pass.

</details>
