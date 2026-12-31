> **Draft note (delete before filing).** Draft, not filed. F615, lower priority. **HOLD UNTIL 2027-01-10.**
> **Check two things before filing:**
> 1. Upstream RFC [[RFC][Vector] Do you require "transfers" to/from memref/tensors of vectors?](https://discourse.llvm.org/t/rfc-vector-do-you-require-transfers-to-from-memref-tensors-of-vectors/93177) (posted 2026-12-12) proposes forbidding `vector.transfer_read`/`transfer_write` on memrefs and tensors with vector element types, waiting for objections until **2027-01-10**. If accepted, this input will be rejected by the verifier and this report will not be needed.
> 2. Umbrella issue [#227821](https://github.com/llvm/llvm-project/issues/227821) (open as of 2026-12-29) plans to remove `VectorTransferSplitRewritePatterns.cpp` once in-tree producers are updated. Check whether the file still exists before filing.
>
> Lower priority: held pending the RFC and planned removal of the file; reached upstream only through the transform dialect (though an IREE registered CPU pass also runs it); violates the spirit of documented Precondition #2; no real producer found; clean verifier error.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][vector] splitFullAndPartialTransfer emits invalid memref.cast and mismatched scf.if yield for memrefs with vector elements

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux
- IREE check: `d7527a5cff72` (`iree-opt`)

## Reproducer

Note on scope and context upfront:
- Upstream is currently discussing removing support for `vector.transfer_read`/`transfer_write` on memrefs/tensors with vector element types ([RFC](https://discourse.llvm.org/t/rfc-vector-do-you-require-transfers-to-from-memref-tensors-of-vectors/93177)), and [#227821](https://github.com/llvm/llvm-project/issues/227821) plans to remove `VectorTransferSplitRewritePatterns.cpp`.
- The rewrite's `Preconditions` comment requires the memref rank and vector rank to be equal; both are rank 2 here (satisfying the letter of the precondition), but only 1 dimension is transferred because the memref element type is itself `vector<8xf32>`. The precondition check does not reject this.
- No upstream regular pass invokes this rewrite—only `transform.apply_patterns.vector.split_transfer_full_partial` under `--transform-interpreter`—and no real producer was found (an upstream test in `mlir/test/Dialect/X86/vector-contract-prepare-loops.mlir` uses a similar memref-of-vectors read, with `in_bounds`). It fails cleanly in verification rather than miscompiling.

`vector-element.mlir`:
```mlir
func.func @split_vector_transfer_read_2d(%A: memref<?x8xvector<8xf32>>, %i: index, %j: index) -> vector<4x8xf32> {
  %c0 = arith.constant 0 : index
  %f0 = arith.constant dense<0.0> : vector<8xf32>

  %1 = vector.transfer_read %A[%i, %j], %f0 : memref<?x8xvector<8xf32>>, vector<4x8xf32>

  return %1: vector<4x8xf32>
}
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root : !transform.any_op {transform.readonly}) {
    %func_op = transform.structured.match ops{["func.func"]} in %root : (!transform.any_op) -> !transform.op<"func.func">
    transform.apply_patterns to %func_op {
      transform.apply_patterns.vector.split_transfer_full_partial split_transfer_strategy = "vector-transfer"
    } : !transform.op<"func.func">
    transform.yield
  }
}
```

Command:
```console
$ mlir-opt vector-element.mlir --transform-interpreter
```

This is `@split_vector_transfer_read_2d` and its transform sequence from `mlir/test/Dialect/Vector/vector-transfer-full-partial-split.mlir`, with only the memref element type changed from `f32` to `vector<8xf32>` and the padding changed accordingly to `dense<0.0> : vector<8xf32>`. The unmodified upstream test exits 0.

## Expected behaviour

Either `splitFullAndPartialTransfer` declines to match memrefs with vector element types (returning failure), or it allocates a compatible buffer and yields all indices on both branches of `scf.if`. `vector.transfer_read`'s current specification explicitly allows vector element types on the source memref.

## Actual behaviour

```
vector-element.mlir:1:1: error: 'memref.cast' op operand type 'memref<4x8xf32>' and result type 'memref<?x8xvector<8xf32>, strided<[8, 1]>>' are cast incompatible
func.func @split_vector_transfer_read_2d(%A: memref<?x8xvector<8xf32>>, %i: index, %j: index) -> vector<4x8xf32> {
^
vector-element.mlir:1:1: note: see current operation: %10 = "memref.cast"(%3) : (memref<4x8xf32>) -> memref<?x8xvector<8xf32>, strided<[8, 1]>>
```

Running with `--verify-each=false` exits 0 and shows three related bugs in the rewritten IR:
1. The slow path allocates `memref<4x8xf32>` (scalar element type) and casts it to `memref<?x8xvector<8xf32>, strided<[8, 1]>>` (which fails verification above).
2. The `scf.if` has 3 results, and the fast path yields 3 values (`%12, %arg2, %arg3`), whereas the slow path yields only 2 values (`%11, %1`).
3. The rewritten `vector.transfer_read` uses `(%7#0, %7#1, %arg3, %3)`: its second index is still `%arg3` instead of the third `scf.if` result.

In IREE (`d7527a5cff72`), running the same input through `iree-llvmcpu-virtual-vector-lowering` hits the same root cause under both split strategies:
- `--pass-pipeline='builtin.module(func.func(iree-llvmcpu-virtual-vector-lowering{split-transfers=vector-transfers}))'` fails with the same `'memref.cast' op ... are cast incompatible` error.
- `--pass-pipeline='builtin.module(func.func(iree-llvmcpu-virtual-vector-lowering{split-transfers=linalg-copy}))'` (the strategy used by IREE's CPU pipeline) fails with:
  `error: 'memref.copy' op requires the same element type for all operands`
  (`"memref.copy"(%12, %13) : (memref<?x?xvector<8xf32>, strided<[8, 1], offset: ?>>, memref<?x?xf32, strided<[8, 1]>>) -> ()`).

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `VectorTransferFullPartialRewriter`, `split_transfer_full_partial`, `splitFullAndPartialTransfer` and checked commit history of `VectorTransferSplitRewritePatterns.cpp` on 2026-12-29; no report of this bug found.
- Umbrella issue #227821 (open) plans to remove `VectorTransferSplitRewritePatterns.cpp` as part of removing `in_bounds`.
- Issue #250140 (open) is a similar assumption about scalar memref elements in a different pass (`convert-vector-to-scf`).
- Discourse RFC: https://discourse.llvm.org/t/rfc-vector-do-you-require-transfers-to-from-memref-tensors-of-vectors/93177.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`splitFullAndPartialTransfer` assumes the source memref has scalar elements and that `xferOp.getTransferRank()` equals the memref rank:

1. The temporary buffer is allocated with the full vector shape and scalar element type:
   https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/VectorTransferSplitRewritePatterns.cpp#L569-L574
2. `getCastCompatibleMemRefType` does not verify that `aT` and `bT` have the same element type; it returns `aT.getElementType()`:
   https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/VectorTransferSplitRewritePatterns.cpp#L155-L164
3. Both slow-path helpers cast `alloc` to `compatibleMemRefType` (or copy into it) and yield only `xferOp.getTransferRank()` zeros instead of `xferOp.getIndices().size()` zeros:
   https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/VectorTransferSplitRewritePatterns.cpp#L280-L286
   https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/VectorTransferSplitRewritePatterns.cpp#L332-L337
4. Only the first `1 + xferOp.getTransferRank()` operands of `xferReadOp` are replaced:
   https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/VectorTransferSplitRewritePatterns.cpp#L600-L603

Meanwhile, `splitFullAndPartialTransferPrecondition` does not check for vector element types or that `transferRank == memrefRank`:
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/VectorTransferSplitRewritePatterns.cpp#L101-L115

**Possible fix direction (not tried):**

Reject memrefs with vector element types (or check `getShapedType().getElementType() == getVectorType().getElementType()` and `getCastCompatibleMemRefType` element-type equality) in `splitFullAndPartialTransferPrecondition`, unless the RFC removes vector-element transfer ops or #227821 deletes this file first.

</details>
