> Draft, not filed. I do not plan to file it unless someone asks. F370.
> Lower because the result of the program does not change. Only the request not to inline is lost, and argument and result attributes; `--convert-func-to-llvm` does not carry them over either (#225258). Nothing was found that sets `no_inline` on a `func.call`.
> [F140](../../upstream-comments/127772.md) and [F309](normalize-memrefs-drops-call-attributes.md) are the same class at other places.

# [fuzzer-found][mlir][sparse] sparse-tensor-codegen drops no_inline and other attributes of func.call, and --inline then inlines the call

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`call.mlir`:
```mlir
#SparseVector = #sparse_tensor.encoding<{
  map = (d0) -> (d0 : compressed),
  crdWidth = 64,
  posWidth = 32
}>
func.func @sparse_nop_multi_ret(%arg0: tensor<?xf64, #SparseVector>,
                                %arg1: tensor<?xf64, #SparseVector>) ->
                                (tensor<?xf64, #SparseVector>, tensor<?xf64, #SparseVector>) {
  return %arg0, %arg1 : tensor<?xf64, #SparseVector>, tensor<?xf64, #SparseVector>
}
func.func @sparse_nop_call(%arg0: tensor<?xf64, #SparseVector>,
                           %arg1: tensor<?xf64, #SparseVector>) ->
                           (tensor<?xf64, #SparseVector>, tensor<?xf64, #SparseVector>) {
  %1, %2 = call @sparse_nop_multi_ret(%arg0, %arg1) <no_inline> :
                           (tensor<?xf64, #SparseVector>, tensor<?xf64, #SparseVector>) ->
                           (tensor<?xf64, #SparseVector>, tensor<?xf64, #SparseVector>)
  return %1, %2: tensor<?xf64, #SparseVector>, tensor<?xf64, #SparseVector>
}
```

Commands:
```console
$ mlir-opt call.mlir --sparse-tensor-codegen
$ mlir-opt call.mlir --sparse-tensor-codegen --inline
```

These are two functions of `mlir/test/Dialect/SparseTensor/codegen.mlir`; I only added `<no_inline>` to the call. I ran the commands on the commit above.

## Expected behaviour

The call keeps `<no_inline>`, and `--inline` keeps the call. Without `--sparse-tensor-codegen` it does. With tensors that are not sparse, it does with `--sparse-tensor-codegen` too.

## Actual behaviour

Both commands succeed. The first one drops `<no_inline>` (types left out):

```mlir
    %0:8 = call @sparse_nop_multi_ret(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7) : ...
```

The second one leaves no call in the module: it was inlined.

`arg_attrs`, `res_attrs` and discardable attributes of the call are dropped as well. `--sparsification-and-bufferization` runs the same conversion and also drops `<no_inline>`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `SparseCallConverter`, `sparse-tensor-codegen func.call no_inline`, `func.call no_inline dropped`, `func.call no_inline` on 2026-12-25; no report of this bug found.
- Same class, other places: #225258 and PR #227672 (`-convert-func-to-llvm`), PR #127772 (the signature conversion of `func.call`). All are open, and neither PR changes this file.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`SparseCallConverter` creates the new call from the callee, the result types and the flattened operands only:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/SparseTensor/Transforms/SparseTensorCodegen.cpp#L586-L589

The inliner looks at `no_inline` of the call:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Func/Extensions/InlinerExtension.cpp#L32-L38

The upstream test `one-shot-module-bufferize.mlir` expects that bufferization keeps `<no_inline>` when it rewrites a call.

**Possible fix direction (hypothesis):**

Copy `no_inline` and the discardable attributes to the new call. `arg_attrs` and `res_attrs` have to be spread, because one sparse tensor becomes several operands or results.

</details>
