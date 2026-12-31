> **Draft note (delete before filing).** Draft, not filed. F641, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: valid IR (`vector.multi_reduction` reducing along a scalable dimension into a fixed-width vector that feeds `xegpu.convert_layout`) causes registered pass `--xegpu-blocking` (`UnrollMultiReductionOp` in `XeGPUUnroll.cpp`) to emit verifier-invalid `vector.extract_strided_slice`. No producer was found: XeGPU itself does not use scalable vectors, and the symptom is a verifier error rather than a crash or wrong result. Distinct from #250128 (`VectorUnroll.cpp`), though both patterns need fixing because `xegpu-blocking` registers both.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][XeGPU] xegpu-blocking UnrollMultiReductionOp ignores scalable dimensions and emits invalid vector.extract_strided_slice

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`scalable.mlir`:
```mlir
gpu.module @test {
  func.func @reduction_scalable(%src: vector<4x8x[32]xf32>, %dst: memref<4x8xf32>) {
    %acc = arith.constant dense<0.0> : vector<4x8xf32>
    %red = vector.multi_reduction <add>, %src, %acc [2] : vector<4x8x[32]xf32> to vector<4x8xf32>
    %conv = xegpu.convert_layout %red <{
      input_layout = #xegpu.slice<#xegpu.layout<inst_data = [2, 8, 16], lane_layout = [1, 1, 16], lane_data = [1, 1, 1]>, dims = [2]>,
      target_layout = #xegpu.slice<#xegpu.layout<inst_data = [2, 8, 16], lane_layout = [1, 1, 16], lane_data = [1, 1, 1]>, dims = [2]>
    }> : vector<4x8xf32>
    %c0 = arith.constant 0 : index
    vector.store %conv, %dst[%c0, %c0] : memref<4x8xf32>, vector<4x8xf32>
    return
  }
}
```

Command:
```console
$ mlir-opt scalable.mlir --pass-pipeline='builtin.module(gpu.module(xegpu-blocking))'
```

Adapted from `@reduction_reused_parent_unit_leading_inst_data` in `mlir/test/Dialect/XeGPU/propagate-layout-inst-data.mlir`, changing the `vector.multi_reduction` source from fixed `vector<4x8x32xf32>` to scalable `vector<4x8x[32]xf32>` (taking `%src` as an argument).

Caveats:
- XeGPU does not support scalable vectors (there are no references to scalable vectors in `Dialect/XeGPU`), and no upstream or downstream producer was found that feeds a scalable vector into `xegpu-blocking`.
- Only tested standalone on `xegpu-blocking`; the symptom is a clean verifier error, not a crash or wrong result.

## Expected behaviour

`UnrollMultiReductionOp` (and the fallback generic `UnrollMultiReductionPattern` also registered by `xegpu-blocking`) should decline to unroll when a sliced dimension is scalable, leaving the IR valid (or failing cleanly with a diagnostic), rather than emitting an invalid `vector.extract_strided_slice`.

On the unmodified upstream function with a fixed-width source `vector<4x8x32xf32>`, `--pass-pipeline='builtin.module(gpu.module(xegpu-blocking))'` succeeds and exits 0.

## Actual behaviour

`mlir-opt` fails post-pass verification (exit 1):
```
scalable.mlir:4:12: error: 'vector.extract_strided_slice' op expected size at idx=2 to match the corresponding base size from the input vector (16 vs 32)
    %red = vector.multi_reduction <add>, %src, %acc [2] : vector<4x8x[32]xf32> to vector<4x8xf32>
           ^
scalable.mlir:4:12: note: see current operation: %3 = "vector.extract_strided_slice"(%arg0) <{offsets = [0, 0, 0], sizes = [2, 8, 16], strides = [1, 1, 1]}> : (vector<4x8x[32]xf32>) -> vector<2x8x[16]xf32>
```

With `--verify-each=false`, the pass exits 0 and leaves behind four invalid `vector.extract_strided_slice` operations slicing the scalable dimension `[32]` to `[16]`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Related (distinct pattern): open issue #250128 covers the generic patterns in `VectorUnroll.cpp` (including `UnrollMultiReductionPattern`). This bug is in XeGPU's own `UnrollMultiReductionOp` in `XeGPUUnroll.cpp` (added in PR #198307), which has benefit 2 and runs before the generic pattern. Note that fixing only `XeGPUUnroll.cpp` will let `xegpu-blocking` fall back to `VectorUnroll.cpp`'s generic `UnrollMultiReductionPattern` (registered at `XeGPUBlocking.cpp:512`), so both patterns need to reject splitting scalable dimensions.
- Related XeGPU scalable-vector handling: PR #234725 (merged 2026-10-26) skips scalable gather/scatter in `convert-vector-to-xegpu`, and open PR #242569 rejects scalable vectors in `convert-xegpu-to-xevm`.
- Deduplication check: searched `llvm/llvm-project` issues and PRs for `UnrollMultiReductionOp` and checked commits to `mlir/lib/Dialect/XeGPU/Transforms/XeGPUUnroll.cpp` since 2026-12-12 on 2026-12-29; no report of this pattern found.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`UnrollMultiReductionOp::matchAndRewrite` (registered with `benefit = 2`) checks only static divisibility `srcShape[i] % targetShape[i] != 0` without inspecting `srcTy.getScalableDims()`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/Transforms/XeGPUUnroll.cpp#L904-L939

It then creates `vector.extract_strided_slice` tiles with `sizes = targetShape` (`[2, 8, 16]`), splitting the scalable dimension `[32]` into `[16]`, which `vector.extract_strided_slice` rejects:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/Transforms/XeGPUUnroll.cpp#L993-L1001

Because `xegpu-blocking` registers both `populateXeGPUUnrollPatterns` and `vector::populateVectorUnrollPatterns`, bailing out in `UnrollMultiReductionOp` alone would allow the generic `UnrollMultiReductionPattern` (tracked in #250128) to attempt the same unroll:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/Transforms/XeGPUBlocking.cpp#L507-L512

**Possible fix direction (not tried):**

Reject scalable vectors (or scalable dimensions being split) in `UnrollMultiReductionOp::matchAndRewrite` (e.g. `if (srcTy.isScalable()) return failure();`), alongside the generic `VectorUnroll.cpp` fix tracked in #250128.

</details>
