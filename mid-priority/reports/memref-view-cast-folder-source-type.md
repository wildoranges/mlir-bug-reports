> **Draft note (delete before filing).** Draft, not filed. F462, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `canonicalize` is in many pipelines and goes wrong on valid IR with ordinary types. What is missing is the producer: nothing was found that writes a `memref.cast` from an unranked or strided memref in front of a `memref.view`.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][memref] ViewOpMemrefCastFolder looks through casts from unranked and strided memrefs (mlir-opt --canonicalize asserts or creates an invalid memref.view)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`unranked.mlir`:
```mlir
func.func @fold_view_cast(%0: memref<*xi8>) -> memref<i32> {
  %c0 = arith.constant 0 : index
  %1 = memref.cast %0 : memref<*xi8> to memref<?xi8>
  %res = memref.view %1[%c0][] : memref<?xi8> to memref<i32>
  return %res : memref<i32>
}
```

`strided.mlir`:
```mlir
func.func @fold_view_cast(%0: memref<128xi8, strided<[?], offset: ?>>) -> memref<i32> {
  %c0 = arith.constant 0 : index
  %1 = memref.cast %0 : memref<128xi8, strided<[?], offset: ?>> to memref<128xi8>
  %res = memref.view %1[%c0][] : memref<128xi8> to memref<i32>
  return %res : memref<i32>
}
```

Commands:
```console
$ mlir-opt unranked.mlir --canonicalize
$ mlir-opt strided.mlir --canonicalize
```

Both examples start from `@fold_view_cast` in `mlir/test/Dialect/MemRef/canonicalize.mlir`. The first changes the source of the cast to an unranked memref. The second changes the layout of the source, and makes the result of the cast `memref<128xi8>`. I ran the commands on the commit above.

## Expected behaviour

The cast stays, because `memref.view` takes only a ranked source with an identity layout. The unmodified test, which casts from `memref<128xi8>`, folds correctly.

## Actual behaviour

`unranked.mlir`:
```
Casting.h:561: decltype(auto) llvm::cast(const From &) [To = mlir::detail::TypedValue<mlir::MemRefType>, From = mlir::Value]: Assertion `isa<To>(Val) && "cast<Ty>() argument of incompatible type!"' failed.
```

`strided.mlir`:
```
strided.mlir:4:10: error: unsupported map for base memref type 'memref<128xi8, strided<[?], offset: ?>>'
  %res = memref.view %1[%c0][] : memref<128xi8> to memref<i32>
         ^
strided.mlir:4:10: note: see current operation: %1 = "memref.view"(%arg0, %0) : (memref<128xi8, strided<[?], offset: ?>>, index) -> memref<i32>
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ViewOpMemrefCastFolder`, `"memref.view" unranked`, `memref.view canonicalize crash cast`, `canonicalize memref.view unranked memref crash`, `"unsupported map for base memref type"`, `memref.view memref.cast strided layout canonicalization invalid`, `ViewOp::fold memref assertion` on 2026-12-28; no report of this bug found.
- PR #173237 (merged 2025-12-22) removed the restriction of this pattern to casts of a `memref.alloc`, whose result is always ranked.
- PR #183795 (open) adds an attribute to `memref.view`. In this pattern it only changes how the sizes are passed; it does not add the missing check of the source.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The pattern uses the source of any `memref.cast` as the new source of the view:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/MemRef/IR/MemRefOps.cpp#L4076-L4086

For an unranked source the assertion comes from `ViewOp::fold`, which reads the type of the new source:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/MemRef/IR/MemRefOps.cpp#L3979-L3981

The cast folders of `memref.expand_shape` and `memref.collapse_shape` in the same file ask `CastOp::canFoldIntoConsumerOp` first.

**Possible fix direction (not tried):**

Return failure unless the source of the cast is a `MemRefType` with an identity layout. By reading, `canFoldIntoConsumerOp` alone would stop the two reproducers, but not a cast from `memref<1xi8, strided<[2]>>` to `memref<1xi8>`, where both strides are static; `--canonicalize` creates an invalid `memref.view` for that one, too.

</details>
