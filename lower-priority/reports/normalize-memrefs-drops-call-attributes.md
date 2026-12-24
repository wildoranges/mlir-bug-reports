> Draft, not filed. I do not plan to file it unless someone asks. F309.
> Lower because the result of the program does not change. Only hints are lost, `no_inline` and argument attributes, and `--convert-func-to-llvm` does not carry them over either. Nothing was found that sets `no_inline` on a `func.call`.
> [F140](../../upstream-comments/127772.md) is the same class in the signature conversion of the `func` dialect.

# [fuzzer-found][mlir][memref] normalize-memrefs drops no_inline and arg_attrs of func.call, also when there is nothing to normalize

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`call-attrs.mlir`:
```mlir
func.func private @print(memref<8xf64>)
func.func @callee(%A: memref<8xf64>) {
  call @print(%A) : (memref<8xf64>) -> ()
  return
}
func.func @caller(%A: memref<8xf64>) {
  call @callee(%A) <no_inline, arg_attrs = [{llvm.noalias}]> : (memref<8xf64>) -> ()
  return
}
```

Commands:
```console
$ mlir-opt call-attrs.mlir --normalize-memrefs
$ mlir-opt call-attrs.mlir --normalize-memrefs --inline
```

I ran the commands on the commit above.

## Expected behaviour

No memref has a layout map, so the module stays as it is, and `--inline` keeps the call in `@caller`. Without `--normalize-memrefs` it does.

## Actual behaviour

Both commands succeed. The first one drops the attributes:

```mlir
  func.func @caller(%arg0: memref<8xf64>) {
    call @callee(%arg0) : (memref<8xf64>) -> ()
    return
  }
```

The second one therefore inlines the call that was marked `no_inline`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `normalize-memrefs`, `normalize-memrefs no_inline`, `normalize-memrefs arg_attrs` on 2026-12-23; no report of this bug found.
- PR #127772 (open) fixes the same kind of loss in the signature conversion of `func.call`.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`updateFunctionSignature` creates a new `func.call` for every call of a function that can be normalized, whether or not a type changes. It passes only the callee, the result types and the operands:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/MemRef/Transforms/NormalizeMemRefs.cpp#L265-L277

`mlir/lib/Dialect/Func/Utils/Utils.cpp`, line 185, has a similar rewrite that keeps `no_inline`.

**Possible fix direction:**

Copy `arg_attrs`, `res_attrs`, `no_inline` and the discardable attributes. As a local experiment I did that. The attributes then stay, and the tests in `Dialect/{Affine,Arith,Func,GPU,Linalg,MemRef,SCF,SparseTensor,SPIRV,Tensor,Tosa,Vector,XeGPU}`, `Conversion` and `Transforms` give the same results as before.

</details>
