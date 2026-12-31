> Draft, not filed. I do not plan to file it unless someone asks. F449.
> Lower because upstream has the patterns only in test passes, and nothing was found that creates a mask constant in this form. IREE runs the patterns in its CPU and SPIR-V pipelines; its pass asserts on these inputs too.
> [F382](vector-maskedstore-narrow-type-count-truncated.md) is another bug in the same function.

# [fuzzer-found][mlir][vector] Narrow type emulation asserts when the mask of vector.maskedload or vector.maskedstore is a sparse constant

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`maskedload.mlir`:
```mlir
func.func @vector_maskedload_i4_arith_constant(%passthru: vector<8xi4>) -> vector<8xi4> {
  %0 = memref.alloc() : memref<3x8xi4>
  %cst = arith.constant dense<0> : vector<8xi4>
  %mask = arith.constant sparse<[[1], [2], [3], [4]], true> : vector<8xi1>
  %c0 = arith.constant 0 : index
  %1 = vector.maskedload %0[%c0, %c0], %mask, %passthru :
    memref<3x8xi4>, vector<8xi1>, vector<8xi4> into vector<8xi4>
  return %1 : vector<8xi4>
}
```

Command:
```console
$ mlir-opt maskedload.mlir --test-emulate-narrow-int="arith-compute-bitwidth=1 memref-load-bitwidth=8"
```

This is `@vector_maskedload_i4_arith_constant` of `mlir/test/Dialect/Vector/vector-emulate-narrow-type.mlir`. I only changed how the mask is written: the test has `dense<[false, true, true, true, true, false, false, false]>`, which is the same value. I ran the command on the commit above.

## Expected behaviour

The load is converted, as it is with the dense constant (the compressed mask is then `[true, true, true, false]`). Or the pattern does not match, as for a mask that is a function argument.

## Actual behaviour

```
Casting.h:561: decltype(auto) llvm::cast(const From &) [To = mlir::DenseIntElementsAttr, From = mlir::TypedAttr]: Assertion `isa<To>(Val) && "cast<Ty>() argument of incompatible type!"' failed.
```

These give the same assertion:

- the same mask as a `dense_resource` constant;
- `vector.maskedstore` with a sparse mask constant (`@vector_maskedstore_i4_constant_mask` of the same test file, with `arith.constant sparse<[[0], [1], [2], [3]], true>` in place of `vector.constant_mask [4]`);
- the reproducer with `--test-memref-flatten-and-vector-narrow-type-emulation`.

The IREE pass that uses these patterns asserts too (checked with IREE `d7527a5cff72`):

```console
$ iree-opt maskedload.mlir --pass-pipeline="builtin.module(func.func(iree-codegen-emulate-narrow-type))"
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `getCompressedMaskOp`, `ConvertVectorMaskedLoad`, `narrow type emulation sparse constant mask`, `VectorEmulateNarrowType DenseIntElementsAttr`, `maskedload emulate narrow crash`, `"To = mlir::DenseIntElementsAttr"`, `SparseElementsAttr vector crash`, `maskedload constant mask DenseElementsAttr crash`, `sparse elements attribute vector mask cast assertion mlir`, `dense_resource mask vector crash mlir` on 2026-12-28; no report of this bug found.
- PR #116064 (merged 2024-11-15) added the branch for `arith.constant` masks. It names constants of more than one dimension as the limit, not the form of the constant.
- PR #207299 fixed another crash in the same function, for masks that have no defining op.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`getCompressedMaskOp` casts the value of the constant to `DenseIntElementsAttr`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/VectorEmulateNarrowType.cpp#L184-L188

`arith.constant` accepts any elements attribute, and its verifier says so:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Arith/IR/ArithOps.cpp#L350-L354

Another helper of the same dialect that reads a mask constant returns early for a constant that is not dense:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/VectorTransforms.cpp#L1556-L1560

**Possible fix direction (not tried):**

Read the values through `ElementsAttr` (`tryGetValues<bool>`), and return failure if they cannot be read. Or return failure for every constant that is not a `DenseIntElementsAttr`.

</details>
