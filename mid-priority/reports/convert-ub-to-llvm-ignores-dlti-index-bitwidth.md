> **Draft note (delete before filing).** Draft, not filed. F133, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `--convert-ub-to-llvm` ignores the module's DLTI index bitwidth even though its default `index-bitwidth=0` is meant to derive it from the data layout, causing a type mismatch with DLTI-aware passes in the same pipeline. Hand-written reproducer; the vectorizer emits `ub.poison : index` as padding, but that value is unused there.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][UB] convert-ub-to-llvm ignores the DLTI index bitwidth and lowers ub.poison : index to i64

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`poison.mlir`:
```mlir
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 32>>} {
  func.func @poison_index() -> index {
    %0 = ub.poison : index
    return %0 : index
  }
}
```

Commands:
```console
$ mlir-opt poison.mlir --convert-ub-to-llvm
$ mlir-opt poison.mlir --convert-ub-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts | mlir-translate --mlir-to-llvmir
```

This reproducer is hand-written.

## Expected behaviour

With the default `index-bitwidth=0` (`kDeriveIndexBitwidthFromDataLayout`), `--convert-ub-to-llvm` derives the index bitwidth from `dlti.dl_spec` and lowers `ub.poison : index` to `llvm.mlir.poison : i32`, matching `--convert-func-to-llvm` (as well as `--convert-arith-to-llvm` and `--convert-index-to-llvm`).

Passing `--convert-ub-to-llvm=index-bitwidth=32 --convert-func-to-llvm --reconcile-unrealized-casts`, or running `--convert-to-llvm=dynamic`, produces:

```mlir
module attributes {dlti.dl_spec = #dlti.dl_spec<index = 32 : i64>} {
  llvm.func @poison_index() -> i32 {
    %0 = llvm.mlir.poison : i32
    llvm.return %0 : i32
  }
}
```

## Actual behaviour

`--convert-ub-to-llvm` lowers `ub.poison : index` to `i64`:

```mlir
module attributes {dlti.dl_spec = #dlti.dl_spec<index = 32 : i64>} {
  func.func @poison_index() -> index {
    %0 = llvm.mlir.poison : i64
    %1 = builtin.unrealized_conversion_cast %0 : i64 to index
    return %1 : index
  }
}
```

When followed by `--convert-func-to-llvm --reconcile-unrealized-casts`, the two index bitwidths disagree, leaving irreconcilable casts:

```mlir
module attributes {dlti.dl_spec = #dlti.dl_spec<index = 32 : i64>} {
  llvm.func @poison_index() -> i32 {
    %0 = llvm.mlir.poison : i64
    %1 = builtin.unrealized_conversion_cast %0 : i64 to index
    %2 = builtin.unrealized_conversion_cast %1 : index to i32
    llvm.return %2 : i32
  }
}
```

Translating that output with `mlir-translate --mlir-to-llvmir` then fails:

```
error: LLVM Translation failed for operation: builtin.unrealized_conversion_cast
    %1 = builtin.unrealized_conversion_cast %0 : i64 to index
         ^
note: see current operation: %1 = "builtin.unrealized_conversion_cast"(%0) : (i64) -> index
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `UBToLLVM DataLayout` and `convert-ub-to-llvm index`, and checked commits to `mlir/lib/Conversion/UBToLLVM/UBToLLVM.cpp` since 2026-11-16 on 2026-12-29; no report of this bug found.
- Related: #238966 updated `ConvertIndexToLLVMPass` to derive the index bitwidth from `DataLayoutAnalysis`.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`UBToLLVMConversionPass` declares `indexBitwidth` with default `kDeriveIndexBitwidthFromDataLayout` (`0`):

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Conversion/Passes.td#L1592-L1596

However, `UBToLLVMConversionPass::runOnOperation` constructs `LowerToLLVMOptions` and `LLVMTypeConverter` without querying `DataLayoutAnalysis`, so the default `indexBitwidth == 0` path always falls back to 64-bit indices:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/UBToLLVM/UBToLLVM.cpp#L92-L106

By contrast, `ConvertIndexToLLVMPass::runOnOperation` queries `DataLayoutAnalysis` and passes it to both `LowerToLLVMOptions` and `LLVMTypeConverter`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/IndexToLLVM/IndexToLLVM.cpp#L352-L358

**Possible fix direction (not tried):**

Query `const auto &dataLayoutAnalysis = getAnalysis<DataLayoutAnalysis>();`, construct `LowerToLLVMOptions options(&getContext(), dataLayoutAnalysis.getAtOrAbove(getOperation()));`, and pass `&dataLayoutAnalysis` to `LLVMTypeConverter`, keeping the `if (indexBitwidth != kDeriveIndexBitwidthFromDataLayout)` override.

</details>
