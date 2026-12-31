> Draft, not filed. I do not plan to file it unless someone asks. F382.
> Lower because of the sizes (2^31 elements in one vector, 1 GiB of `i4`), and because upstream uses the patterns only in test passes. No real program was found.
> The IREE pass `iree-codegen-emulate-narrow-type`, which is not a test pass, uses the same patterns; on IREE `d7527a5cff72` it asserts in the same place.

# [fuzzer-found][mlir][vector] Narrow type emulation truncates the element count of vector.maskedstore and vector.maskedload to 32 bits (assertion or invalid IR)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`maskedstore.mlir`:
```mlir
func.func @vector_maskedstore_i4(
  %idx1: index,
  %idx2: index,
  %num_elements_to_store: index,
  %value: vector<2147483648xi4>) {

    %0 = memref.alloc() : memref<3x2147483648xi4>
    %mask = vector.create_mask %num_elements_to_store : vector<2147483648xi1>
    vector.maskedstore %0[%idx1, %idx2], %mask, %value :
      memref<3x2147483648xi4>, vector<2147483648xi1>, vector<2147483648xi4>
    return
}
```

Command:
```console
$ mlir-opt maskedstore.mlir --test-emulate-narrow-int="arith-compute-bitwidth=1 memref-load-bitwidth=8"
```

It is `@vector_maskedstore_i4` of `mlir/test/Dialect/Vector/vector-emulate-narrow-type.mlir` with the narrow type options of its first `RUN` line, without `--cse` and `--split-input-file`; I only changed the size 8 to 2147483648. I ran the command on the commit above.

## Expected behaviour

The store becomes a store of `vector<1073741824xi8>`. With 8 elements less, `vector<2147483640xi4>`, the pass writes a store of `vector<1073741820xi8>`.

## Actual behaviour

```
<unknown>:0: error: vector types must have positive constant sizes but got -1073741823
StorageUniquerSupport.h:180: Assertion `succeeded( ConcreteT::verifyInvariants(getDefaultDiagnosticEmitFn(ctx), args...))' failed.
```

The stack has `getCompressedMaskOp`, called from `ConvertVectorMaskedStore::matchAndRewrite`.

- `vector.maskedload` of the same size asserts in the same function.
- With `memref-load-bitwidth=32` both assert, too.
- The same happens with a memref of one dimension (`memref<2147483648xi4>` and one index).
- For `vector<4294967304xi4>` (2^32 + 8) the count becomes 8, and the output is invalid:

```
error: 'arith.select' op failed to verify that all of {true_value, false_value, result} have same type
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ConvertVectorMaskedStore`, `vector.maskedstore narrow type overflow`, `test-emulate-narrow-int crash`, `narrow type emulation overflow`, `getCompressedMaskOp overflow` on 2026-12-25; no report of this bug found.
- PR #208185 (closed, not merged) was about another crash in `getCompressedMaskOp`, for masks that are block arguments.
- PR #188782 (merged 2026-04-16) fixed a truncation to 32 bits of the same kind in the lowering of vector masks.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`ConvertVectorMaskedStore` stores the element count in an `int`:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/VectorEmulateNarrowType.cpp#L895

`ConvertVectorMaskedLoad` keeps it as `int64_t`, but `getCompressedMaskOp` takes an `int`:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/VectorEmulateNarrowType.cpp#L78-L89

The size computed from it is that of the compressed mask type:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/VectorEmulateNarrowType.cpp#L118-L119

**Possible fix direction:**

I did not compile a fix. Both the variable and the parameters of `getCompressedMaskOp` should be `int64_t`.

</details>
