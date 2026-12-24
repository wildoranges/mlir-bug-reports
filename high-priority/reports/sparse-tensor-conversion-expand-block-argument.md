> **Draft note (delete before filing).** F185, high priority; moved up from the mid-priority list on
> 2026-12-22 because the whole upstream `--sparsifier` pipeline crashes on an upstream test input, and upstream already fixed the same bug in the sibling code path (#204712, PR #205487). A comment on the closed #204712 is an alternative to a new issue.
> Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)). Reproduced on `main` @ `d2441c0cada6` (2026-12-22).

# [fuzzer-found][mlir][sparse] --sparse-tensor-conversion (and --sparsifier) segfaults on sparse_tensor.expand of a function argument; #204712 fixed only the codegen path

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`repro.mlir` is the `@sparse_expansion` function of `mlir/test/Dialect/SparseTensor/roundtrip.mlir`, the same input as
#204712:
```mlir
#CSR = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : compressed, d1 : compressed) }>
func.func @sparse_expansion(%arg0: tensor<8x8xf64, #CSR>) -> index {
  %values, %filled, %added, %count = sparse_tensor.expand %arg0
      : tensor<8x8xf64, #CSR> to memref<?xf64>, memref<?xi1>, memref<?xindex>
  return %count : index
}
```

Commands:
```console
$ mlir-opt repro.mlir -o /dev/null && echo verifies
$ mlir-opt repro.mlir --sparse-tensor-conversion
$ mlir-opt repro.mlir --sparsifier
$ mlir-opt repro.mlir --sparse-tensor-codegen
```

I ran these commands on the commit above.

## Expected behaviour

`--sparse-tensor-conversion` should handle a tensor operand that is a block argument, as `--sparse-tensor-codegen`
does since PR #205487.

## Actual behaviour

The runtime-library path segfaults (exit code 139), including through the default `--sparsifier` pipeline (which uses
the runtime library by default); the codegen path, fixed for #204712, is fine:

```console
$ mlir-opt repro.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt repro.mlir --sparse-tensor-conversion
...
#6 ... (anonymous namespace)::SparseTensorExpandConverter::matchAndRewrite(mlir::sparse_tensor::ExpandOp, mlir::sparse_tensor::ExpandOpAdaptor, mlir::ConversionPatt... SparseTensorConversion.cpp:680:14
#7 ... llvm::LogicalResult mlir::ConversionPattern::dispatchTo1To1<mlir::OpConversionPattern<mlir::sparse_tensor::ExpandOp>, mlir::sparse_tensor::ExpandOp>(mlir::Op... DialectConversion.h:1070:15
#8 ... mlir::OpConversionPattern<mlir::sparse_tensor::ExpandOp>::matchAndRewrite(mlir::Operation*, llvm::ArrayRef<mlir::ValueRange>, mlir::ConversionPatternRewriter... DialectConversion.h:715:3
...
#28 ... (anonymous namespace)::SparseTensorConversionPass::runOnOperation() SparseTensorPasses.cpp:280:16
$ mlir-opt repro.mlir --sparsifier
...
#6 ... (anonymous namespace)::SparseTensorExpandConverter::matchAndRewrite(mlir::sparse_tensor::ExpandOp, mlir::sparse_tensor::ExpandOpAdaptor, mlir::ConversionPatt... SparseTensorConversion.cpp:680:14
#7 ... llvm::LogicalResult mlir::ConversionPattern::dispatchTo1To1<mlir::OpConversionPattern<mlir::sparse_tensor::ExpandOp>, mlir::sparse_tensor::ExpandOp>(mlir::Op... DialectConversion.h:1070:15
...
#28 ... (anonymous namespace)::SparseTensorConversionPass::runOnOperation() SparseTensorPasses.cpp:280:16
$ mlir-opt repro.mlir --sparse-tensor-codegen
(module printed, omitted here)
$ echo $?
0
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: Searched open and closed `llvm/llvm-project` issues and PRs for `SparseTensorExpandConverter`, `sparse_tensor.expand` and `sparse-tensor-conversion` crashes on 2026-12-19 and again on 2026-12-22. Same bug in the codegen path: #204712, fixed by PR #205487 (merged 2026-06-30), which changed only `SparseTensorCodegen.cpp`.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to investigate the cause and to draft this report. The input is an upstream test. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`SparseTensorExpandConverter` calls `setInsertionPointAfter(op.getTensor().getDefiningOp())`, which dereferences null
when the tensor is a block argument:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/SparseTensor/Transforms/SparseTensorConversion.cpp#L679-L680

The codegen counterpart has handled this case since PR #205487:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/SparseTensor/Transforms/SparseTensorCodegen.cpp#L915-L919

**Possible fix direction (hypothesis):**

Apply the same block-argument check (or `setInsertionPointAfterValue`) in `SparseTensorConversion.cpp`, with the
`roundtrip.mlir` function as a regression test under `--sparse-tensor-conversion`.

</details>
