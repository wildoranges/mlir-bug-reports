> **Draft note (delete before filing).** Draft, not filed. F516, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: the operation is legal and ordinary, parses cleanly in custom syntax, and its custom printer emits text that MLIR itself cannot re-parse.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][SPIR-V] spirv.CopyMemory prints discardable attributes before `: <type>`, breaking round-trip

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`marked.mlir`:
```mlir
func.func @copy_memory_valid() {
  %0 = spirv.Variable : !spirv.ptr<f32, Function>
  %1 = spirv.Variable : !spirv.ptr<f32, Function>
  spirv.CopyMemory "Function" %0, "Function" %1 : f32 {test.marker = "keep"}
  return
}
```

Command:
```console
$ mlir-opt marked.mlir | mlir-opt
```

This is a minimal `spirv.CopyMemory` function modeled after `@copy_memory_print_maa` in `mlir/test/Dialect/SPIRV/IR/memory-ops.mlir`, with a discardable attribute `{test.marker = "keep"}` in the position accepted by `CopyMemoryOp::parse`.

## Expected behaviour

The printed custom form re-parses cleanly and preserves `{test.marker = "keep"}`.

## Actual behaviour

The first `mlir-opt` accepts the input and prints `{test.marker = "keep"}` before `: f32`:
```mlir
module {
  func.func @copy_memory_valid() {
    %0 = spirv.Variable : !spirv.ptr<f32, Function>
    %1 = spirv.Variable : !spirv.ptr<f32, Function>
    spirv.CopyMemory  "Function" %0,  "Function" %1 {test.marker = "keep"} : f32
    return
  }
}
```

Re-parsing that output fails with exit code 1:
```
<stdin>:5:52: error: expected ':'
    spirv.CopyMemory  "Function" %0,  "Function" %1 {test.marker = "keep"} : f32
                                                   ^
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `"spirv.CopyMemory" attr`, `"CopyMemoryOp::print" spirv`, `"CopyMemoryOp" "parseOptionalAttrDict"`, and `"spirv.CopyMemory" "expected"` on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`CopyMemoryOp::print` prints the optional discardable attribute dictionary before ` : <pointeeType>`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/IR/MemoryOps.cpp#L531-L537

However, `CopyMemoryOp::parse` parses `: <elementType>` first and calls `parser.parseOptionalAttrDict(result.attributes)` afterward:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/IR/MemoryOps.cpp#L563-L567

**Possible fix direction (not tried):**

Move `printer.printOptionalAttrDict(...)` in `CopyMemoryOp::print` after `printer << " : " << pointeeType;` so it matches `CopyMemoryOp::parse` (and `StoreOp::print`).

</details>
