> **Draft note (delete before filing).** Draft, not filed. F533, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: legal op taken directly from an upstream test prints custom assembly that fails to parse back; no existing pass was seen to emit zero-index access chains.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][spirv] spirv.InBoundsAccessChain and spirv.AccessChain with no indices print unparseable assembly

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`empty.mlir` (from `mlir/test/Conversion/SPIRVToLLVM/memory-ops-to-llvm.mlir`, `@in_bounds_access_chain_no_indices` with CHECK comments removed):
```mlir
spirv.func @in_bounds_access_chain_no_indices() "None" {
  %0 = spirv.Variable : !spirv.ptr<!spirv.array<4xf32>, Function>
  %1 = "spirv.InBoundsAccessChain"(%0) : (!spirv.ptr<!spirv.array<4xf32>, Function>) -> !spirv.ptr<!spirv.array<4xf32>, Function>
  %2 = spirv.Load "Function" %1 : !spirv.array<4xf32>
  spirv.Return
}
```

Command:
```console
$ mlir-opt empty.mlir --split-input-file > printed.mlir
$ mlir-opt printed.mlir --mlir-print-op-generic
```

Replacing `spirv.InBoundsAccessChain` with `spirv.AccessChain` reproduces the same failure.

## Expected behaviour

Printing a verified `spirv.InBoundsAccessChain` or `spirv.AccessChain` with zero indices produces assembly that `mlir-opt` can parse back to the same IR (as it does when one index is present).

## Actual behaviour

`mlir-opt` prints a dangling comma before `->`:
```mlir
%1 = spirv.InBoundsAccessChain %0[] : !spirv.ptr<!spirv.array<4 x f32>, Function>,  -> !spirv.ptr<!spirv.array<4 x f32>, Function>
```

Re-parsing `printed.mlir` fails (exit 1):
```
error: expected non-function type
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `InBoundsAccessChain`, `"spirv.AccessChain" "empty"`, `"spirv.InBoundsAccessChain" "expected non-function type"`, and `"SPIRVMemoryOps.td" "assemblyFormat"` on 2026-12-29; no report of this bug found. (Issue #226054 / PR #241145 report a similar unguarded variadic `type(...)` in `test.call_with_segments`.)

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

Both `SPIRV_AccessChainOp` and `SPIRV_InBoundsAccessChainOp` have `Variadic<SPIRV_Integer>:$indices` and verify cleanly with zero indices (`verifyAccessChain`), but their declarative `assemblyFormat` emits `,` unconditionally before `type($indices)`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/SPIRV/IR/SPIRVMemoryOps.td#L77-L79
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/SPIRV/IR/SPIRVMemoryOps.td#L149-L151

`OpFormatGen` generates `parser.parseTypeList(indicesTypes)` for a variadic `type(...)`, which requires at least one type. In the same file, `SPIRV_PtrAccessChainOp` and `SPIRV_InBoundsPtrAccessChainOp` guard the comma and type list with an optional group `(`,` type($indices)^)?`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/SPIRV/IR/SPIRVMemoryOps.td#L252-L254
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/SPIRV/IR/SPIRVMemoryOps.td#L384-L386

**Possible fix direction (not tried):**

Wrap `,` `type($indices)` in an optional group `(`,` type($indices)^)?` in both `SPIRV_AccessChainOp` and `SPIRV_InBoundsAccessChainOp`.

</details>
