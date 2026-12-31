> **Draft note (delete before filing).** Draft, not filed. F617, lower priority. I do not plan to file it unless someone asks.
> Lower priority: reached upstream only through the transform dialect (`transform.structured.vectorize` / `transform.structured.vectorize_children_and_apply_patterns`), not through any regular upstream pass or IREE pipeline (without a custom transform script); requires a tensor of `!llvm.ptr` elements that no real program produces; fails with a clean verifier error.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][linalg] vectorizeAsInsertSliceOp creates an arith.constant with null value attribute for pointer element types

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

Caveats upfront:
- No real program or producer pass was found that constructs or vectorizes `tensor.insert_slice` on `!llvm.ptr` elements.
- Upstream reaches `vectorizeAsInsertSliceOp` only through the transform dialect (`transform.structured.vectorize` and, by code inspection, `transform.structured.vectorize_children_and_apply_patterns`), not through a regular pass or registered pipeline. (Note that `transform.structured.vectorize`'s description states that targets "must be Linalg ops", though upstream's own `insert-slice.mlir` test targets `tensor.insert_slice` and `linalg::vectorize` explicitly handles it.)
- It fails cleanly during IR verification rather than crashing or miscompiling.

`pointer.mlir`:
```mlir
func.func private @insert_slice_static_sizes(%source: tensor<?x3x?x1x!llvm.ptr>) -> tensor<5x3x!llvm.ptr> {
  %c2 = arith.constant 2 : index
  %init = tensor.empty() : tensor<5x3x!llvm.ptr>

  %source_slice = tensor.extract_slice %source[0, %c2, 0, 0] [1, 1, 5, 1] [1, 1, 1, 1] : tensor<?x3x?x1x!llvm.ptr> to tensor<5x1x!llvm.ptr>
  %res = tensor.insert_slice %source_slice into %init[0, %c2] [5, 1] [1, 1] : tensor<5x1x!llvm.ptr> into tensor<5x3x!llvm.ptr>

  return %res : tensor<5x3x!llvm.ptr>
}

module attributes {transform.with_named_sequence} {
 transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
   %0 = transform.structured.match ops{["tensor.insert_slice"]} in %arg0 : (!transform.any_op) -> !transform.any_op
   transform.structured.vectorize %0 vector_sizes [8, 1] : !transform.any_op
   transform.yield
 }
}
```

Command:
```console
$ mlir-opt pointer.mlir --transform-interpreter
```

This is `@insert_slice_static_sizes` and its transform sequence from `mlir/test/Dialect/Linalg/vectorization/insert-slice.mlir`, with only the element type changed from `i32` to `!llvm.ptr`. The unmodified `i32` test exits 0.

## Expected behaviour

Either `vectorizeInsertSliceOpPrecondition` declines to match element types that have no zero attribute (producing a silenceable failure), or `vectorizeAsInsertSliceOp` uses `ub.poison` for the unused padding value rather than emitting an invalid `arith.constant`.

## Actual behaviour

```
pointer.mlir:6:10: error: 'arith.constant' op requires attribute 'value'
  %res = tensor.insert_slice %source_slice into %init[0, %c2] [5, 1] [1, 1] : tensor<5x1x!llvm.ptr> into tensor<5x3x!llvm.ptr>
         ^
pointer.mlir:6:10: note: see current operation: %3 = "arith.constant"() : () -> !llvm.ptr
```

With `--verify-each=false`, the pass exits 0 and leaves `%4 = "arith.constant"() : () -> !llvm.ptr` in the IR as the padding operand of `vector.transfer_read`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `vectorizeAsInsertSliceOp`, `insert_slice vectorize getZeroAttr` and checked recent commits to `Vectorization.cpp` on 2026-12-29; no report of this bug found.
- PR #146088 (merged 2025-06-30) switched `vector.transfer_read`'s default padding from zero to `ub.poison` elsewhere, but did not update `vectorizeAsInsertSliceOp`.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`vectorizeInsertSliceOpPrecondition` checks `VectorType::isValidElementType(sourceType.getElementType())`, which accepts `!llvm.ptr`, while its comment assumes a zero constant can always be built for the padding value:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Linalg/Transforms/Vectorization.cpp#L1973-L2001

`vectorizeAsInsertSliceOp` then passes the result of `rewriter.getZeroAttr(elemType)` directly to `arith::ConstantOp::create` without checking whether it is null:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Linalg/Transforms/Vectorization.cpp#L3022-L3028

`Builder::getZeroAttr` returns `{}` for non-numeric types such as `!llvm.ptr`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/IR/Builders.cpp#L333-L351

**Possible fix direction (not tried):**

Create `ub::PoisonOp` for the unused padding value (matching PR #146088), or check that `getZeroAttr(elemType)` is non-null in `vectorizeInsertSliceOpPrecondition`.

</details>
