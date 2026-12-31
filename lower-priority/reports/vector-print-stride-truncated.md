> Draft, not filed. I do not plan to file it unless someone asks. F381.
> Lower because of the sizes: the inner dimensions need 2^31 or more elements and the outer one more than one row, and `vector.print` is an op for debugging. No real program was found.
> The wrong index is read from the output of the pass. It was not executed: whenever the index is wrong, the flattened vector has at least 2^32 elements, and LLVM IR has no fixed-length vector of that size.

# [fuzzer-found][mlir][vector] Lowering an n-D vector.print to SCF truncates the stride to 32 bits (wrong elements), and asserts when the element count overflows int64_t

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`stride.mlir`:
```mlir
func.func @vector_print_vector(%arg0: vector<2x2147483648xf32>) {
  vector.print %arg0 : vector<2x2147483648xf32>
  return
}
```

`count.mlir`:
```mlir
func.func @vector_print_vector(%arg0: vector<2147483648x4294967296xf32>) {
  vector.print %arg0 : vector<2147483648x4294967296xf32>
  return
}
```

Commands:
```console
$ mlir-opt stride.mlir --convert-vector-to-scf
$ mlir-opt count.mlir --convert-vector-to-scf
```

They are `@vector_print_vector` of `mlir/test/Conversion/VectorToSCF/vector-to-scf.mlir`; I only changed the sizes. I ran the commands on the commit above.

## Expected behaviour

The pass flattens the vector and prints the element `i * 2147483648 + j` of it in row `i` and column `j`. For the second input, whose 2^63 elements do not fit in an `int64_t`, the pattern does not match or an error is reported.

## Actual behaviour

In the output for `stride.mlir` the stride is negative (shortened):

```mlir
%c-2147483648 = arith.constant -2147483648 : index
%0 = vector.shape_cast %arg0 : vector<2x2147483648xf32> to vector<4294967296xf32>
scf.for %arg1 = %c0 to %c2 step %c1 {
  scf.for %arg2 = %c0 to %c2147483648 step %c1 {
    %2 = arith.muli %arg1, %c-2147483648 : index
    %3 = arith.addi %arg2, %2 : index
    %4 = vector.extract %0[%3] : f32 from vector<4294967296xf32>
```

Row 1 uses the indices −2147483648 to −1. The last one means poison in `vector.extract`, all others are out of bounds. For `vector<2x4294967296xf32>` the stride becomes 0, and row 1 prints the elements of row 0. For `vector<2147483648x2xf32>`, which has as many elements as the first input, the indices are right.

The second command asserts:

```
<unknown>:0: error: vector types must have positive constant sizes but got -9223372036854775808
StorageUniquerSupport.h:180: Assertion `succeeded( ConcreteT::verifyInvariants(getDefaultDiagnosticEmitFn(ctx), args...))' failed.
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `DecomposePrintOpConversion`, `vector.print overflow`, `convert-vector-to-scf vector.print crash`, `vector.print large vector crash`, `vector.print flatten`, `vector.print stride overflow` on 2026-12-25; no report of this bug found.
- PR #188782 (merged 2026-04-16) fixed a truncation to 32 bits of the same kind in the lowering of vector masks.
- PR #222117 (merged 2026-10-26) fixed an overflow of the element count in the verifier of `tensor.collapse_shape` and `tensor.expand_shape`.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`auto currentStride = 1;` declares an `int`, and the sizes are multiplied into it:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/VectorToSCF/VectorToSCF.cpp#L833-L843

The size of the flattened vector is a product without a check for overflow:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/VectorToSCF/VectorToSCF.cpp#L783-L786

If this product wraps to a positive number, as for `vector<3x6148914691236517206xf32>`, the pattern creates a `vector.shape_cast` between different element counts, and the verifier of that op asserts.

**Possible fix direction:**

I did not compile a fix. Declare `int64_t currentStride`, and use `ShapedType::tryGetNumElements` for the flattened size, with `notifyMatchFailure` if it has no value.

</details>
