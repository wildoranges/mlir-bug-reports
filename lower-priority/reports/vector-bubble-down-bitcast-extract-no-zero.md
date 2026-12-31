> **Draft note (delete before filing).** Draft, not filed. F642, lower priority.
> Lower: upstream only registers `populateBubbleVectorBitCastOpPatterns` in the test pass `test-vector-to-vector-lowering` (though IREE registers it in production passes such as `iree-codegen-optimize-vector-transfer`, which also asserts standalone), and no program or upstream test was found that places `!llvm.byte` inside an MLIR `vector` type. Only tested on an assertions-enabled build.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][vector] BubbleDownVectorBitCastForExtract passes null getZeroAttr to arith.constant and asserts on vector<!llvm.byte>

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`byte.mlir`:
```mlir
func.func @bubble_down_bitcast_in_extract(%src: vector<4x!llvm.byte<32>>) -> (f16, f16) {
  %0 = vector.bitcast %src : vector<4x!llvm.byte<32>> to vector<8xf16>
  %1 = vector.extract %0[3] : f16 from vector<8xf16>
  %2 = vector.extract %0[4] : f16 from vector<8xf16>
  return %1, %2: f16, f16
}
```

Command:
```console
$ mlir-opt byte.mlir --pass-pipeline='builtin.module(func.func(test-vector-to-vector-lowering{unroll=true}))'
```

This is `@bubble_down_bitcast_in_extract` from `mlir/test/Dialect/Vector/vector-transforms.mlir` with only the source vector element type changed from `f32` to `!llvm.byte<32>` (`!llvm.byte` implements `VectorElementTypeInterface`, and `vector.bitcast` verifies because 4×32 = 8×16 bits).

Caveats:
- No upstream or downstream producer was found that puts `!llvm.byte` inside an MLIR `vector` (no upstream test uses `!llvm.byte` in a vector, and importing LLVM IR produces LLVM dialect ops rather than `vector.bitcast`).
- Upstream only exposes `populateBubbleVectorBitCastOpPatterns` through the test pass `test-vector-to-vector-lowering` (`TestVectorTransforms.cpp:70`). Downstream, IREE registers the same pattern set in production passes (`iree-codegen-optimize-vector-transfer`, `LLVMCPU/ConvertToLLVM`, `LLVMGPU/ConvertToROCDL`), and `iree-opt` crashes on `byte.mlir` when running `iree-codegen-optimize-vector-transfer` standalone; no full pipeline run was tested.
- Only tested on an assertions-enabled build; alternatively, maintainers could choose to restrict `vector.bitcast` element types in the verifier.

## Expected behaviour

`BubbleDownVectorBitCastForExtract` should either use `ub.poison` for the single-element dummy vector (whose sole element is immediately overwritten by `vector.insert`) or check whether `rewriter.getZeroAttr(packedVecType)` returns a non-null attribute and return `failure()` otherwise—leaving the valid input IR unchanged instead of creating an `arith.constant` with a null `value` attribute.

On the original upstream function with `vector<4xf32>`, the pass succeeds and exits 0.

## Actual behaviour

`mlir-opt` aborts with an assertion failure during greedy rewriting/folding (exit 134), both with and without `unroll=true` and with `--verify-each=false`:
```
Matchers.h:93: bool mlir::detail::constant_op_binder<mlir::Attribute>::match(Operation *) [AttrT = mlir::Attribute]: Assertion `succeeded(result) && "expected ConstantLike op to be foldable"' failed.
```

Downstream, IREE's `iree-codegen-optimize-vector-transfer` (checked with `iree-opt` of IREE `d7527a5cff72`) hits the exact same assertion (exit 134):
```console
$ iree-opt byte.mlir --pass-pipeline='builtin.module(func.func(iree-codegen-optimize-vector-transfer))'
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Precedent / related PRs:
  - PR #116518 (merged 2024-11-19) fixed a crash in the same pattern (`BubbleDownVectorBitCastForExtract`) by returning `failure()` on non-static extract indices.
  - PR #238629 (merged 2026-11-09) made `Builder::getZeroAttr` return null for non-`DenseElementType` vector elements.
- Deduplication check: searched `llvm/llvm-project` issues and PRs for `BubbleDownVectorBitCastForExtract` and `"expected ConstantLike op to be foldable"`, and checked commits to `mlir/lib/Dialect/Vector/Transforms/VectorTransforms.cpp` since 2026-12-12 on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`BubbleDownVectorBitCastForExtract::matchAndRewrite` passes the result of `rewriter.getZeroAttr(packedVecType)` directly to `arith::ConstantOp::create` without checking for a null attribute:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/VectorTransforms.cpp#L646-L654

`Builder::getZeroAttr` returns `{}` for types it does not handle (including `!llvm.byte` vectors):

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/IR/Builders.cpp#L333-L351

This produces an invalid `arith.constant` without a `value` attribute. When the greedy rewriter subsequently tries to fold the consuming `vector.insert`, `constant_op_binder::match` folds the `ConstantLike` op, sees failure, and asserts:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/IR/Matchers.h#L85-L94

Notice that the zero vector is only a 1-element placeholder whose sole element is immediately overwritten by `vector.insert` (unlike `LowerVectorBitCast.cpp`, which uses `ub::PoisonOp` for this purpose):

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/LowerVectorBitCast.cpp#L66-L75

**Possible fix direction (not tried):**

Check `TypedAttr zeroAttr = rewriter.getZeroAttr(packedVecType); if (!zeroAttr) return failure();` before creating the `arith.constant`, or initialize `packedVecType` with `ub::PoisonOp` (or `vector::FromElementsOp` / `vector::BroadcastOp`).

</details>
