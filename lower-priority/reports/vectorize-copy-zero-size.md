> Draft, not filed. I do not plan to file it unless someone asks. F460.
> Lower because upstream uses the pattern only in a test pass and in a transform op, and `--canonicalize` erases such a copy first. IREE has the pattern in a production pass, but on an empty copy that pass stops earlier, in code of its own.

# [fuzzer-found][mlir][linalg] vectorizeCopy asserts on a memref.copy with a dimension of size 0

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`copy.mlir`:
```mlir
func.func @test_vectorize_copy(%A : memref<3x0x1xf32>, %B : memref<3x0x1xf32>) {
  memref.copy %A, %B : memref<3x0x1xf32> to memref<3x0x1xf32>
  return
}
```

Command:
```console
$ mlir-opt copy.mlir --test-linalg-transform-patterns=test-patterns
```

This is `@test_vectorize_copy` of `mlir/test/Dialect/Linalg/vectorization/linalg-ops-with-patterns.mlir`; I only changed the shape from `8x16` to `3x0x1`. With the transform script of that test, which applies `transform.structured.vectorize_children_and_apply_patterns`, `mlir-opt --transform-interpreter` gives the same assertion.

An unmodified upstream test gives it with the first command, too. It does not run this pass itself, but it has two copies of empty shapes, with the comment "Copying an empty shape should do nothing (and should not crash)":

```console
$ mlir-opt mlir/test/mlir-runner/copy.mlir --test-linalg-transform-patterns=test-patterns
```

## Expected behaviour

The copy is left alone or erased. No element is copied.

## Actual behaviour

```
<unknown>:0: error: vector types must have positive constant sizes but got 3, 0, 1
mlir-opt: mlir/include/mlir/IR/StorageUniquerSupport.h:180: static ConcreteT mlir::detail::StorageUserBase<mlir::VectorType, [...]>::get(MLIRContext *, Args &&...) [...]: Assertion `succeeded( ConcreteT::verifyInvariants(getDefaultDiagnosticEmitFn(ctx), args...))' failed.
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `vectorizeCopy`, `CopyVectorizationPattern`, `memref.copy vectorize zero size`, `memref.copy vectorization crash`, `vectorize_children_and_apply_patterns crash`, `"vector types must have positive constant sizes"` on 2026-12-28; no report of this bug found.
- Issue #239609 (open) is another crash in the same function: on unranked memrefs, in a cast before this line.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`vectorizeCopy` requires static shapes and valid element types, and then uses the shape of the memref as the shape of a vector:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Linalg/Transforms/Vectorization.cpp#L2680-L2692

The precondition for vectorizing Linalg ops in the same file declines such shapes:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Linalg/Transforms/Vectorization.cpp#L2264-L2271

**Possible fix direction (not tried):**

Return failure if a dimension is 0, or erase the copy, as the canonicalization pattern `FoldEmptyCopy` does.

</details>
