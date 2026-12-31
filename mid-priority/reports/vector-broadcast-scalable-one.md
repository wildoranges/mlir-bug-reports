> **Draft note (delete before filing).** Draft, not filed. F572, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `--convert-vector-to-llvm` (as well as IREE's `--iree-convert-to-llvm` and onnx-mlir's `--convert-vector-to-llvm`) emits invalid IR on scalable vector broadcasts that the verifier allows (`1 -> [1]`) of ordinary 2D/3D `f32` vectors. No upstream producer pass was found emitting same-rank `1 -> [1]` broadcasts, which decides the tier.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][vector] BroadcastOpLowering ignores scalable flags and mis-lowers 1 -> [1] broadcasts to invalid IR

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`broadcast_end.mlir`:
```mlir
func.func @broadcast_stretch_at_end(%arg0: vector<4x1xf32>) -> vector<4x[1]xf32> {
  %0 = vector.broadcast %arg0 : vector<4x1xf32> to vector<4x[1]xf32>
  return %0 : vector<4x[1]xf32>
}
```

`broadcast_start.mlir`:
```mlir
func.func @broadcast_stretch_at_start(%arg0: vector<1x4xf32>) -> vector<[1]x4xf32> {
  %0 = vector.broadcast %arg0 : vector<1x4xf32> to vector<[1]x4xf32>
  return %0 : vector<[1]x4xf32>
}
```

Commands:
```console
$ mlir-opt broadcast_end.mlir --convert-vector-to-llvm
$ mlir-opt broadcast_start.mlir --convert-vector-to-llvm
```

`broadcast_end.mlir` is `@broadcast_stretch_at_end` from `mlir/test/Conversion/VectorToLLVM/vector-to-llvm.mlir` with the trailing result dimension changed from `3` to `[1]`. `broadcast_start.mlir` is the `[1]` counterpart of `@broadcast_stretch_at_start` (`vector<1x4xf32> to vector<[3]x4xf32>`) added in PR #225021.

## Expected behaviour

Stretching a fixed unit dimension `1` to a scalable dimension `[1]` (runtime extent `vscale`) is valid: `isBroadcastableTo`, which the verifier uses, says `// 1 -> [N] is fine` (`VectorOps.cpp:498`), and `VectorOps.td` gives the source coordinate 0 for a fixed source dimension of size 1. The sentence "any scalable unit dimension, `[1]`, must match exactly" in the same description is, as the verifier reads it, about a `[1]` in the source.
- `broadcast_end.mlir` should lower by extracting each of the 4 rows (`vector<1xf32>`) and broadcasting each scalar to `vector<[1]xf32>`, just as `vector<4x1xf32> to vector<4x[3]xf32>` does.
- `broadcast_start.mlir` should detect `m == 0`, hit the scalable outer-dimension guard (`dstType.getScalableDims()[0]`), and fail cleanly leaving `vector.broadcast` untouched, just as `vector<1x4xf32> to vector<[3]x4xf32>` does.

## Actual behaviour

`BroadcastOpLowering` replaces the `vector.broadcast` with its fixed-size source `%arg0`, producing invalid IR:

```
error: type of return operand 0 ('vector<4x1xf32>') doesn't match function result type ('vector<4x[1]xf32>') in function @broadcast_stretch_at_end
```

And for `broadcast_start.mlir`:
```
error: type of return operand 0 ('vector<1x4xf32>') doesn't match function result type ('vector<[1]x4xf32>') in function @broadcast_stretch_at_start
```

The same bug occurs for middle-dimension stretching (`vector<4x1x2xf32> to vector<4x[1]x2xf32>`), and also reproduces in `iree-opt --iree-convert-to-llvm` and `onnx-mlir-opt --convert-vector-to-llvm`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Related PRs: #225021 (merged 2026-09-24, fixed scalable outer-dim guard for `1 -> [3]`, missing `1 -> [1]` because static sizes match), #212197 (merged 2026-08-06, disallowed cross-rank duplication over a scalable leading dim).
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `BroadcastOpLowering scalable`, `LowerVectorBroadcast scalable`, `vector.broadcast scalable "[1]" OR unit convert-vector-to-llvm`, and `"All trailing dimensions are the same" OR BroadcastOpLowering vector.broadcast` on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

In `BroadcastOpLowering::matchAndRewrite`, the loop looking for the first mismatching dimension compares only `getDimSize(r)` without comparing `getScalableDims()[r]`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/LowerVectorBroadcast.cpp#L90-L103

For any same-rank multi-element source stretching `1` to `[1]`, every static size matches, so `m` stays `-1` and line 101 blindly runs `rewriter.replaceOp(op, op.getSource())` despite `srcType != dstType`.

**Possible fix direction (not tried):**

Include scalable flags in the dimension comparison at line 94:
```cpp
if (srcType.getDimSize(r) != dstType.getDimSize(r) ||
    srcType.getScalableDims()[r] != dstType.getScalableDims()[r]) {
```

</details>
