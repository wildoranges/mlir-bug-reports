> **Draft note (delete before filing).** Draft, not filed. F616, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: assertion crash on valid IR in `LinalgCopyVTRForwardingPattern`, which is run by upstream's registered transform op `transform.structured.vectorize_children_and_apply_patterns` (and `--test-linalg-transform-patterns`) as well as IREE's production CPU pass `iree-codegen-generic-vectorization{enable-vector-masking=true}`. Missing a real producer of `memref.copy` from an unranked source to a ranked subview.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][linalg] LinalgCopyVTRForwardingPattern asserts when memref.copy has an unranked source

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux
- IREE check: `d7527a5cff72` (`iree-opt`, assertions enabled)

## Reproducer

Caveats upfront:
- No real program or producer pass was found that creates a `memref.copy` from an unranked source (`memref<*xf32>`) to a ranked subview (`memref<16xf32>`).
- Upstream has no regular registered pass invoking `LinalgCopyVTRForwardingPattern`; it is reached upstream via the registered transform op `transform.structured.vectorize_children_and_apply_patterns` (`--transform-interpreter`) and via `--test-linalg-transform-patterns=test-vector-transfer-forwarding-patterns`. IREE's registered pass `iree-codegen-generic-vectorization{enable-vector-masking=true}` (enabled by IREE's CPU pipeline on x86, RISC-V, and AArch64 SVE/SME) runs the same pattern.
- Only tested on an assertions-enabled build.

`unranked.mlir` (for `--test-linalg-transform-patterns` and IREE):
```mlir
func.func @testAllocRead(%in: memref<*xf32>) -> vector<32 x f32> {
  %c0 = arith.constant 0: index
  %f0 = arith.constant 0.0: f32
  %alloc = memref.alloc() : memref<32 x f32>
  %subview = memref.subview %alloc[0][16][1] : memref<32 x f32> to memref<16 x f32>
  memref.copy %in, %subview : memref<*xf32> to memref<16 x f32>
  %0 = vector.transfer_read %alloc[%c0], %f0 {in_bounds = [true]} : memref<32 x f32>, vector<32 x f32>
  memref.dealloc %alloc : memref<32 x f32>
  return %0: vector<32 x f32>
}
```

Command:
```console
$ mlir-opt unranked.mlir --test-linalg-transform-patterns=test-vector-transfer-forwarding-patterns
```

It also reproduces without a test pass via `--transform-interpreter` (`unranked-transform.mlir`):
```mlir
func.func @testAllocRead(%in: memref<*xf32>) -> vector<32xf32> {
  %c0 = arith.constant 0 : index
  %f0 = arith.constant 0.0 : f32
  %alloc = memref.alloc() : memref<32xf32>
  %subview = memref.subview %alloc[0][16][1] : memref<32xf32> to memref<16xf32>
  memref.copy %in, %subview : memref<*xf32> to memref<16xf32>
  %0 = vector.transfer_read %alloc[%c0], %f0 {in_bounds = [true]} : memref<32xf32>, vector<32xf32>
  memref.dealloc %alloc : memref<32xf32>
  return %0 : vector<32xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%module: !transform.any_op {transform.readonly}) {
    %func = transform.structured.match ops{["func.func"]} in %module : (!transform.any_op) -> !transform.any_op
    %vec = transform.structured.vectorize_children_and_apply_patterns %func : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
```

```console
$ mlir-opt unranked-transform.mlir --transform-interpreter
```

This is `@testAllocRead` from `mlir/test/Dialect/Linalg/forward-vector-transfers.mlir`, with only `%in`'s type changed from `memref<? x f32>` to `memref<*xf32>`. The unmodified test (with `memref<?xf32>`) exits 0 under both commands.

## Expected behaviour

`LinalgCopyVTRForwardingPattern` returns match failure when the `memref.copy` source is unranked, since `memref.copy` accepts `AnyRankedOrUnrankedMemRef` whereas `vector.transfer_read` requires a ranked memref or tensor.

## Actual behaviour

Both upstream commands abort with exit code 134:
```
VectorUtils.cpp:525: Value mlir::vector::createReadOrMaskedRead(OpBuilder &, Location, Value, const VectorType &, std::optional<Value>, bool, ArrayRef<Value>, AffineMap): Assertion `sourceShape.size() == (permutationMap ? permutationMap.getNumDims() : static_cast<size_t>(vecToReadRank)) && "expected source rank to match permutation map dims or vector rank."' failed.
```

The assertion is reached from `LinalgCopyVTRForwardingPattern::matchAndRewrite` (`Vectorization.cpp:3319`).

In IREE (`d7527a5cff72`, whose pinned LLVM predates PR #253838), running `iree-opt unranked.mlir --pass-pipeline='builtin.module(func.func(iree-codegen-generic-vectorization{enable-vector-masking=true}))'` aborts with:
```
BuiltinTypeInterfaces.h.inc:638: int64_t mlir::ShapedType::getRank() const: Assertion `(*this).hasRank() && "cannot query rank of unranked shaped type"' failed.
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `LinalgCopyVTRForwardingPattern`, `createReadOrMaskedRead unranked` and checked recent commits to `Vectorization.cpp` and `VectorUtils.cpp` on 2026-12-29; no report of this bug found.
- PR #253838 (merged 2026-12-18) updated `LinalgCopyVTRForwardingPattern` to call `vector::createReadOrMaskedRead` instead of `vector::TransferReadOp::create` (part of #227821); it did not add a ranked check on `copyOp.getSource()`.
- PR #254203 (open as of 2026-12-29) makes the corresponding masking update to the write counterpart `LinalgCopyVTWForwardingPattern`.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`LinalgCopyVTRForwardingPattern::matchAndRewrite` asserts that the copy's target is a ranked `MemRefType`, but never checks whether `copyOp.getSource()` is ranked before forwarding it into `vector::createReadOrMaskedRead`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Linalg/Transforms/Vectorization.cpp#L3277-L3289
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Linalg/Transforms/Vectorization.cpp#L3311-L3323

`createReadOrMaskedRead` then compares `sourceShape.size()` (0 for `UnrankedMemRefType`) against `permutationMap.getNumDims()` (1) and asserts:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Utils/VectorUtils.cpp#L513-L525

Note that `vector.transfer_read` itself requires a ranked source (`VectorOps.cpp:5274`).

**Possible fix direction (not tried):**

Check `isa<MemRefType>(copyOp.getSource().getType())` in `LinalgCopyVTRForwardingPattern::matchAndRewrite` and return `rewriter.notifyMatchFailure` when the copy source is unranked.

</details>
