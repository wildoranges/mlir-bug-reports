> Draft, not filed. I do not plan to file it unless someone asks. F273.
> **Read the RFC first**: [Do you require "transfers" to/from memref/tensors of vectors?](https://discourse.llvm.org/t/rfc-vector-do-you-require-transfers-to-from-memref-tensors-of-vectors/93177) (2026-12-12) proposes to reject sources with a vector element type, and waits for objections until 2027-01-10. If it is accepted, this report is not needed.
> Until then, a short reply there is enough: "One more data point for removing the support: with a 0-D vector on either side, the verifier itself asserts, e.g. on `vector.transfer_read %m[%i], %pad : memref<8xvector<f32>>, vector<f32>`. `verifyTransferOp` calls `getShape().back()` in the branch for vector elements; the branch for scalar elements handles rank 0."

# [fuzzer-found][mlir][vector] The verifier of vector.transfer_read and transfer_write asserts on a 0-D vector when the source has vector elements

## LLVM version and environment

- Commit: `4c1d8c919dca9542fa703245445f8c8523a44d61` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`repro.mlir`:
```mlir
func.func @read(%m: memref<8xvector<f32>>, %i: index) -> vector<f32> {
  %pad = arith.constant dense<0.0> : vector<f32>
  %r = vector.transfer_read %m[%i], %pad : memref<8xvector<f32>>, vector<f32>
  return %r : vector<f32>
}
```

Command:
```console
$ mlir-opt repro.mlir
```

I ran this command on the commit above. The input is hand-written. I found no program or pass that transfers from or to a memref with 0-D vector elements.

## Expected behaviour

The verifier should accept the op or reject it with a message. I do not know which one is intended. The description of the op does not exclude 0-D vectors, and `vector.load` with the same types is accepted.

## Actual behaviour

```console
$ mlir-opt repro.mlir
mlir-opt: llvm/include/llvm/ADT/ArrayRef.h:151: const T &llvm::ArrayRef<long>::back() const [T = long]: Assertion `!empty()' failed.
```

`vector.transfer_write` and tensor sources assert too. So does a 0-D result with elements that are not 0-D, which is invalid in any case:

```mlir
%r = vector.transfer_read %m[%i], %pad {permutation_map = affine_map<(d0) -> (d0)>} : memref<8xvector<4xf32>>, vector<f32>
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `verifyTransferOp`, `transfer_read 0-D vector element type` on 2026-12-22; no report of this bug found.
- PR #239164 added a check of the element types just before these lines, and PR #245111 forbids `vector.mask` around such transfers. The RFC comes from the second one.
- PR #254989 (open) stops the lowering of permutation maps for such transfers (#250140). It does not change the verifier.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

In the branch for vector elements, `verifyTransferOp` takes the last dimension of both vectors:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/Vector/IR/VectorOps.cpp#L5282-L5287

The shape of a 0-D vector is empty. The branch for scalar elements uses 1 in this case:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/Vector/IR/VectorOps.cpp#L5312-L5313

**Possible fix direction:**

Use 1 here as well. As a local experiment I did that in both places. The reproducer, the write and the tensor form are then accepted, the last example gets the existing message about the bitwidth of the minor 1-D vector, and the tests in `Dialect/Vector` and `Conversion` still pass.

</details>
