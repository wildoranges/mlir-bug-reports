> Draft, not filed. I do not plan to file it unless someone asks. F297.
> Lower: the size is unrealistic (a vector of 512 MiB as an element, only in the type), and it is in the verifier. An open RFC proposes to remove transfers with vector elements (see [F273](transfer-verifier-0d-vector-element.md)); these lines would go with them.

# [fuzzer-found][mlir][vector] The verifier of vector.transfer_read and transfer_write divides by zero when the vector element of the source has a multiple of 2^32 bits

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`read.mlir`:
```mlir
func.func @read(%m: memref<8xvector<134217728xf32>>, %i: index, %pad: vector<134217728xf32>) -> vector<134217728xf32> {
  %0 = vector.transfer_read %m[%i], %pad : memref<8xvector<134217728xf32>>, vector<134217728xf32>
  return %0 : vector<134217728xf32>
}
```

Command:
```console
$ mlir-opt read.mlir
```

No pass is needed. I ran the command on the commit above.

## Expected behaviour

The op verifies, as it does with 134217727 elements.

## Actual behaviour

`mlir-opt` dies with SIGFPE (exit code 136 on x86_64), with `verifyTransferOp` on the stack. This does not depend on assertions. `vector.transfer_write` with the same types dies in the same way.

The same truncation also makes the verifier accept an op that it should reject. This one, whose sizes are not a multiple of each other, is accepted; with 134217727 it is rejected:

```mlir
%0 = vector.transfer_read %m[%i], %pad : memref<8xvector<3xf32>>, vector<134217728xf32>
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `verifyTransferOp`, `vector.transfer_read division by zero`, `vector.transfer_read verifier overflow` on 2026-12-23; no report of this bug found.
- #237545 (closed) is about the element types in the same verifier.
- [F298](smt-bv-repeat-verifier-width-truncation.md) of the same list is the same mistake in the SMT dialect.

## AI Declaration

A solver query of my automated MLIR testing tool listed verifiers that put a size into a narrower type; this bug was then found by reading the code of one of them. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The number of bits is computed in 64 bits and stored in an `unsigned`. 134217728 × 32 is 2^32, so it becomes 0:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/IR/VectorOps.cpp#L5282-L5288

**Possible fix direction:**

Use `uint64_t`. As a local experiment I did that. The input above then verifies, the second one is rejected, and the tests in `Dialect/Vector` and `Conversion/{VectorToLLVM,VectorToSCF,VectorToXeGPU}` still pass.

</details>
