> **Draft note (delete before filing).** Draft, not filed. F611, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: a registered pass (`xegpu-sg-to-lane-distribute`, also triggered via `--gpu-lower-to-xevm-pipeline=xegpu-op-level=subgroup zebin-chip=cri`) emits verifier-invalid `vector.shape_cast` on valid `xegpu.convert_layout` IR. Caveats: the default `workgroup` level of `gpu-lower-to-xevm-pipeline` does not reach this because `xegpu-blocking` strips `inst_data` earlier; no real producer was found for a `convert_layout` with `inst_data` on only one side; redistributing a 1-column value across two lane groups is degenerate (a no-op); and the symptom is a clean verifier error.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][XeGPU] xegpu-sg-to-lane-distribute emits invalid vector.shape_cast on a 1-column xegpu.convert_layout

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

Caveats up front:
- The default `workgroup` level of `gpu-lower-to-xevm-pipeline` does not reach this bug, because `xegpu-blocking` strips `inst_data` first and the `convert_layout` is then folded away; triggering it via the pipeline requires `xegpu-op-level=subgroup`.
- No pass or upstream test was found that produces a `xegpu.convert_layout` with `inst_data` on only one layout and not the other.
- Splitting a 1-column value (`vector<8x1xbf16>`) across two lane groups is degenerate (by wrap-around semantics, every lane receives the same `8x1` slice), so real programs have little reason to write this exact conversion.
- The reproducer is modified from `@broadcast_to_column_per_lane_group` in `mlir/test/Dialect/XeGPU/sg-to-lane-distribute-convert-layout-slice.mlir` by adding `inst_data = [2, 1, 1]` to `input_layout` and changing `vector<8x2xbf16>` to `vector<8x1xbf16>`.
- The failure is a clean verifier error (exit 1), not a crash or silent miscompilation.

`one-column.mlir`:
```mlir
gpu.module @xevm_module {
gpu.func @broadcast_to_column_per_lane_group() {
  %src = "test.some_op"() : () -> vector<8x1xbf16>
  %cvt = xegpu.convert_layout %src
    <{
      input_layout = #xegpu.slice<#xegpu.layout<inst_data = [2, 1, 1], lane_layout = [1, 1, 16], lane_data = [1, 1, 1]>, dims = [2]>,
      target_layout = #xegpu.slice<#xegpu.layout<lane_layout = [8, 1, 2], lane_data = [4, 1, 1], order = [0, 2, 1]>, dims = [0]>
    }> : vector<8x1xbf16>
  gpu.return
}
}
```

Commands:
```console
$ mlir-opt one-column.mlir '--xevm-attach-target=module=xevm_* chip=cri' --xegpu-sg-to-lane-distribute
$ mlir-opt one-column.mlir '--gpu-lower-to-xevm-pipeline=xegpu-op-level=subgroup zebin-chip=cri'
```

## Expected behaviour

`SgToLaneConvertLayoutDeinterleaveSelect` is documented as handling conversions that distribute two columns to two lane groups. When the value has only 1 column (`valueType.getDimSize(1) == 1`), the pattern should not match (or the earlier no-op `convert_layout` pattern should fold the conversion away) instead of emitting a `vector.shape_cast` with mismatched element counts.

## Actual behaviour

Both commands fail verification with the same error:
```
one-column.mlir:4:10: error: 'vector.shape_cast' op has different number of elements at source (4) and result (8)
  %cvt = xegpu.convert_layout %src
         ^
one-column.mlir:4:10: note: see current operation: %9 = "vector.shape_cast"(%8) : (vector<4xbf16>) -> vector<8x1xbf16>
```

With `--verify-each=false`, `--xegpu-sg-to-lane-distribute` exits 0 and emits:
```mlir
%1 = "vector.shape_cast"(%0) : (vector<8x1xbf16>) -> vector<8xbf16>
%2:2 = "vector.deinterleave"(%1) : (vector<8xbf16>) -> (vector<4xbf16>, vector<4xbf16>)
...
%8 = "arith.select"(%7, %2#0, %2#1) : (i1, vector<4xbf16>, vector<4xbf16>) -> vector<4xbf16>
%9 = "vector.shape_cast"(%8) : (vector<4xbf16>) -> vector<8x1xbf16>
```

Keeping the 2-column type `vector<8x2xbf16>` while still adding `inst_data = [2, 1, 1]` exits 0, because deinterleaving 16 elements produces two `vector<8xbf16>` halves that match `vector<8x1xbf16>`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `SgToLaneConvertLayoutDeinterleaveSelect`, `xegpu convert_layout deinterleave`, `matchElementLaneRedistribution`, `xegpu convert_layout shape_cast different number of elements`, and checked recent commits to `mlir/lib/Dialect/XeGPU/Transforms/XeGPUSgToLaneDistribute.cpp` on 2026-12-29; no report of this bug found.
- Related PR: PR #222693 (merged 2026-09-24) introduced `SgToLaneConvertLayoutDeinterleaveSelect`.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`SgToLaneConvertLayoutDeinterleaveSelect::matchAndRewrite` checks that `distributedTarget` has shape `{valueType.getDimSize(0), 1}`, but does not verify that `valueType.getDimSize(1) == 2`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/Transforms/XeGPUSgToLaneDistribute.cpp#L2514-L2520

When `valueType` is `vector<8x1xbf16>`, wrap-around distribution leaves `distributedTarget` as `vector<8x1xbf16>`, which satisfies `{valueType.getDimSize(0), 1}`. The pattern then flattens the 8 elements, splits them with `vector.deinterleave` into two `vector<4xbf16>` values, selects one half, and casts the 4-element vector back to `vector<8x1xbf16>`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/Transforms/XeGPUSgToLaneDistribute.cpp#L2538-L2554

Separately, the earlier no-op `convert_layout` pattern did not fold this conversion away because `SliceAttr::isCompatibleWith` delegates to `compareDistributedCoordsForAllIds`, which compares coordinate lists whose counts differ when one side carries `inst_data = [2, 1, 1]` (4 block origins vs 8 element origins):

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/IR/XeGPUDialect.cpp#L1330-L1355
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/IR/XeGPUDialect.cpp#L185-L191

**Possible fix direction (not tried):**

Check `valueType.getDimSize(1) == 2` in `SgToLaneConvertLayoutDeinterleaveSelect::matchAndRewrite` (next to the `distributedTarget.getShape()` check) and return `notifyMatchFailure` otherwise.

</details>
