> **Draft note (delete before filing).** Draft, not filed. F576, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `xegpu-vector-linearize` (used by `gpu-lower-to-xevm-pipeline`) and `transform.apply_conversion_patterns.vector.linearize` emit verifier-invalid IR on valid ordinary scalable `vector.broadcast` ops (including an unmodified upstream test), but no production pass was seen to emit a broadcast that reaches `LinearizeVectorBroadcast` inside `xegpu-vector-linearize` and fails.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][vector] LinearizeVectorBroadcast emits invalid 1-D vector.broadcast for scalable unit-dimension source vectors

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`broadcast-scalable-3d.mlir` (unmodified `@no_fold_bcast_scalable_unit_dim_axis_shift` from `mlir/test/Dialect/Vector/canonicalize/vector-to-shape-cast.mlir`):
```mlir
func.func @no_fold_bcast_scalable_unit_dim_axis_shift(%arg0: vector<1x[1]x1xf32>) -> vector<4x[1]x1xf32> {
  %0 = vector.broadcast %arg0 : vector<1x[1]x1xf32> to vector<1x[1]x4xf32>
  %1 = vector.shape_cast %0 : vector<1x[1]x4xf32> to vector<4x[1]x1xf32>
  return %1 : vector<4x[1]x1xf32>
}
```

Command:
```console
$ mlir-opt broadcast-scalable-3d.mlir --pass-pipeline='builtin.module(xegpu-vector-linearize)'
```

The same pattern also fails through the vector linearization transform op on a 1-D scalable source (`@broadcast_vec2d_from_vec1d_unit_scalable_dim` from `mlir/test/Dialect/Vector/vector-broadcast-lowering-transforms.mlir`):

`broadcast-scalable-transform.mlir`:
```mlir
module attributes {transform.with_named_sequence} {
  func.func @broadcast_vec2d_from_vec1d_unit_scalable_dim(%arg0: vector<[1]xf32>) -> vector<4x[1]xf32> {
    %0 = vector.broadcast %arg0 : vector<[1]xf32> to vector<4x[1]xf32>
    return %0 : vector<4x[1]xf32>
  }
  transform.named_sequence @__transform_main(%module: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %module : (!transform.any_op) -> !transform.any_op
    transform.apply_conversion_patterns to %func {
      transform.apply_conversion_patterns.vector.linearize shuffle_like_ops = true
    } with type_converter {
      transform.apply_conversion_patterns.vector.linearize_type_converter
    } <partial_conversion> : !transform.any_op
    transform.yield
  }
}
```

Command:
```console
$ mlir-opt broadcast-scalable-transform.mlir --transform-interpreter
```

## Expected behaviour

`LinearizeVectorBroadcast` should not match scalable source vectors (a scalable `[1]` dimension has runtime length `vscale`, not 1, so flattening does not yield a valid single-element broadcast). Either the op is left unlinearized by `isLinearizable` or conversion fails cleanly with `failed to legalize` (as it does for `vector<[4]x1xf32> -> vector<[4]x3xf32>`), without emitting verifier-invalid IR. On the corresponding fixed-size test `@fold_bcast_all_fixed_unit_dims` (`vector<1x1x1xf32> -> vector<1x1x4xf32>`), `xegpu-vector-linearize` succeeds cleanly.

## Actual behaviour

For `broadcast-scalable-3d.mlir`:
```
broadcast-scalable-3d.mlir:2:8: error: 'vector.broadcast' op dimension mismatch ([1] vs. [4])
  %0 = vector.broadcast %arg0 : vector<1x[1]x1xf32> to vector<1x[1]x4xf32>
       ^
broadcast-scalable-3d.mlir:2:8: note: see current operation: %3 = "vector.broadcast"(%2) : (vector<[1]xf32>) -> vector<[4]xf32>
```

With `--verify-each=false`, the pass exits 0 and leaves the invalid `"vector.broadcast"(%2) : (vector<[1]xf32>) -> vector<[4]xf32>` in the output.

For `broadcast-scalable-transform.mlir`:
```
broadcast-scalable-transform.mlir:3:10: error: 'vector.broadcast' op dimension mismatch ([1] vs. [4])
    %0 = vector.broadcast %arg0 : vector<[1]xf32> to vector<4x[1]xf32>
         ^
broadcast-scalable-transform.mlir:3:10: note: see current operation: %0 = "vector.broadcast"(%arg0) : (vector<[1]xf32>) -> vector<[4]xf32>
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `LinearizeVectorBroadcast`, `"only broadcasts of single elements can be linearized"`, `"vector.broadcast" scalable linearize`, `"vector.broadcast" "dimension mismatch" "[1]"`, `xegpu-vector-linearize scalable`, and `VectorLinearize scalable` on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`LinearizeVectorBroadcast::matchAndRewrite` checks only `vecType.getNumElements() != 1` (also storing the `int64_t` result in `int`) without checking `!vecType.isScalable()`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/VectorLinearize.cpp#L842-L862

Because `getNumElements()` returns the product of base dimension sizes (`1` for `vector<[1]x1xf32>` and `vector<[1]xf32>`), the pattern matches scalable vectors with base product 1 and constructs a 1-D `vector.broadcast` from `vector<[1]xf32>` to `vector<[4]xf32>`, which `BroadcastOp::verify()` rejects (stretching a scalable `[1]` dimension is disallowed). For comparison, `BroadcastOpLowering` guards the analogous single-element check with `!srcType.isScalable()`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/LowerVectorBroadcast.cpp#L55-L56

**Possible fix direction (not tried):**

Reject scalable vector sources in `LinearizeVectorBroadcast::matchAndRewrite` (and use `int64_t` for `numElements`), and consider returning `false` in `isLinearizable` for `vector.broadcast` ops whose source is not a scalar or single-element fixed vector so partial conversion leaves them intact instead of failing legalization.

</details>
