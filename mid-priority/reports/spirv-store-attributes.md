> **Draft note (delete before filing).** Draft, not filed. F515, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: the operation is legal and ordinary, and its custom printer emits text that MLIR itself cannot re-parse (unlike the untyped-pointer form, which round-trips cleanly).
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][SPIR-V] spirv.Store custom parser omits discardable attributes for typed pointers, breaking round-trip

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`marked.mlir`:
```mlir
func.func @simple_store(%arg0 : f32) -> () {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  "spirv.Store"(%0, %arg0) {test.marker = "keep"} : (!spirv.ptr<f32, Function>, f32) -> ()
  return
}
```

Command:
```console
$ mlir-opt marked.mlir | mlir-opt
```

This is `@simple_store` from `mlir/test/Dialect/SPIRV/IR/memory-ops.mlir`, rewritten in generic form with a discardable attribute `{test.marker = "keep"}`.

## Expected behaviour

The printed custom form re-parses cleanly and preserves `{test.marker = "keep"}`, matching the untyped-pointer form tested in `mlir/test/Dialect/SPIRV/IR/memory-ops.mlir` (`@untyped_store`).

## Actual behaviour

The first `mlir-opt` prints:
```mlir
module {
  func.func @simple_store(%arg0: f32) {
    %0 = spirv.Variable : !spirv.ptr<f32, Function>
    spirv.Store "Function" %0, %arg0 : f32 {test.marker = "keep"}
    return
  }
}
```

Re-parsing that output fails with exit code 1:
```
<stdin>:4:43: error: expected operation name in quotes
    spirv.Store "Function" %0, %arg0 : f32 {test.marker = "keep"}
                                          ^
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `"spirv.Store" parseOptionalAttrDict`, `"spirv.Store" attr round`, `"StoreOp::parse" spirv`, and `"spirv.Store" discardable` on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`StoreOp::print` always prints discardable attributes after `: <type>`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/IR/MemoryOps.cpp#L493-L499

In `StoreOp::parse`, the untyped-pointer branch calls `parser.parseOptionalAttrDict(result.attributes)` after parsing the element type:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/IR/MemoryOps.cpp#L454-L462

However, the typed-pointer branch omits `parser.parseOptionalAttrDict(result.attributes)` after `parser.parseType(elementType)`, leaving the printed attribute dictionary unconsumed:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/IR/MemoryOps.cpp#L467-L481

**Possible fix direction (not tried):**

Call `parser.parseOptionalAttrDict(result.attributes)` in the typed-pointer branch of `StoreOp::parse` right after `parser.parseType(elementType)`.

</details>
