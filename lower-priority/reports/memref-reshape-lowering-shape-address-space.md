> Draft, not filed. I do not plan to file it unless someone asks. F362.
> Lower because the final result is right: `mlir-translate` takes the address space from the base pointer, so the LLVM IR reads the shape from the right address space. Only the LLVM dialect IR in between is wrong, and its verifier does not notice. No real program was found; `one-shot-bufferize` writes such an op from a hand-written tensor program whose encoding names the memory space, but only with `use-encoding-for-memory-space`, which is off by default.
> The same loop has two other mistakes that this report leaves out: it ignores the offset of the shape memref (the experimental PR #192644 changes that), and it loads the elements with the converted index type (`i64` in this run) even if the shape has `i32` elements.

# [fuzzer-found][mlir][memref] The lowering of memref.reshape to an unranked memref drops the address space of the shape operand (ill-typed llvm.getelementptr)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`reshape.mlir`:
```mlir
func.func @memref_reshape(%input : memref<2x3xf32>, %shape : memref<?xindex, 3>) {
  %output = memref.reshape %input(%shape)
                : (memref<2x3xf32>, memref<?xindex, 3>) -> memref<*xf32>
  return
}
```

Command:
```console
$ mlir-opt reshape.mlir --finalize-memref-to-llvm
```

The function is `@memref_reshape` of `mlir/test/Conversion/MemRefToLLVM/convert-dynamic-memref-ops.mlir`; I only changed the type of the shape from `memref<?xindex>` to `memref<?xindex, 3>`. I ran the command on the commit above.

## Expected behaviour

The shape is read through a `!llvm.ptr<3>`, as in the lowering to a ranked result:

```mlir
    %12 = llvm.getelementptr inbounds|nuw %11[%10] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i64
    %13 = llvm.load %12 : !llvm.ptr<3> -> i64
```

(This is the output for a shape of type `memref<2xindex, 3>` and a result of type `memref<?x?xf32>`.)

## Actual behaviour

The `llvm.getelementptr` turns a pointer to address space 3 into one to address space 0, and the load uses it:

```mlir
    %31 = llvm.getelementptr %24[%27] : (!llvm.ptr<3>, i64) -> !llvm.ptr, i64
    %32 = llvm.load %31 : !llvm.ptr -> i64
```

`mlir-translate --mlir-to-llvmir` hides it. After `--finalize-memref-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts` it prints:

```llvm
  %48 = getelementptr [8 x i8], ptr addrspace(3) %41, i64 %44
  %49 = load i64, ptr addrspace(3) %48, align 4
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `memref.reshape address space`, `memref.reshape memory space llvm`, `MemRefReshapeOpLowering`, `GEPOp verifier address space` on 2026-12-25; no report of this bug found.
- PR #192644 (open, experimental) changes how the same code computes the pointer to the shape, not its address space.
- PR #237806 (merged) fixed a missing address space cast in the lowering of `memref.dealloc`.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The result type of the `llvm.getelementptr` is always a pointer to address space 0:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/MemRefToLLVM/MemRefToLLVM.cpp#L1699-L1705

The base comes from the descriptor of the shape and has the address space of the shape:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/MemRefToLLVM/MemRefToLLVM.cpp#L1667

LLVM IR does not allow a `getelementptr` that changes the address space ("GEP address space doesn't match type"). `LLVM::GEPOp::verify` does not check it.

**Possible fix direction:**

Use `shapeOperandPtr.getType()` as the result type. A check in `LLVM::GEPOp::verify` would have found this. I have not tried either.

</details>
