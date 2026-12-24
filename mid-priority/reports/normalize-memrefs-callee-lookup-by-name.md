> **Draft note (delete before filing).** F307, mid priority. Not filed. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: the pass is in the VMVX pipeline of IREE and in the NNPA pipeline of onnx-mlir, the input is valid, and the pass breaks a rule of its own description. But nothing was found that produces such an input. It needs two symbol tables in one module with a function of the same name, and a memref with a layout map in both.
> It fails in about half of the runs, so run the command several times. Without address space randomization (`setarch -R`) every run gives the same result, but which one depends on the command line and the environment.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][memref] normalize-memrefs looks up callees by name only, so a function of the same name in another module makes it change the wrong signature (invalid IR in about half of the runs)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`same-name.mlir`:
```mlir
#tile = affine_map<(i) -> (i floordiv 4, i mod 4)>
func.func @caller(%A: memref<8xf64, #tile>) -> index {
  %p = memref.extract_aligned_pointer_as_index %A : memref<8xf64, #tile> -> index
  call @helper(%A) : (memref<8xf64, #tile>) -> ()
  return %p : index
}
func.func @helper(%A: memref<8xf64, #tile>) {
  return
}
gpu.module @kernels {
  func.func @helper(%A: memref<8xf64, #tile>) {
    return
  }
}
```

Command:
```console
$ for i in $(seq 20); do mlir-opt same-name.mlir --normalize-memrefs > /dev/null 2>&1; echo $?; done | sort | uniq -c
```

The functions follow `@some_func_A`, `@some_func_B` and `@some_func_C` of `mlir/test/Dialect/MemRef/normalize-memrefs.mlir`. I ran the command on the commit above.

## Expected behaviour

`@caller` has an op that is not `MemRefsNormalizable`, so neither `@caller` nor the `@helper` that it calls is changed. The description of the pass says: "If a function contains any operations that are not MemRefNormalizable, then the function and any functions that call or call it will not be modified."

## Actual behaviour

54 of 100 runs failed:

```
same-name.mlir:4:3: error: 'func.call' op operand type mismatch: expected operand type 'memref<2x4xf64>', but provided 'memref<8xf64, affine_map<(d0) -> (d0 floordiv 4, d0 mod 4)>>' for operand number 0
```

In these runs the pass changed the signature of the called `@helper` but not the call. If the function in `@kernels` has another name, all 100 runs succeed.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `normalize-memrefs`, `NormalizeMemRefs callee nested module`, `normalize-memrefs gpu.func` on 2026-12-23; no report of this bug found.
- #205712 (open) is another bug in the same pass: it crashes when the caller is not a `func.func`.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`setCalleesAndCallersNonNormalizable` compares only the name of the callee with the functions that are left, and stops at the first match:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/MemRef/Transforms/NormalizeMemRefs.cpp#L130-L144

`normalizableFuncs` holds the functions of all nested modules. It is a `DenseSet` ordered by pointer values, so the address decides which `@helper` comes first. If it is the one in `@kernels`, the called one stays in the set and is normalized.

**Possible fix direction:**

Look the callee up through the symbol table (`SymbolTable::lookupNearestSymbolFrom`) and check whether it is in the set. As a local experiment I did that. 40 of 40 runs then succeed, and the tests in `Dialect/{Affine,Arith,Func,GPU,Linalg,MemRef,SCF,SparseTensor,SPIRV,Tensor,Tosa,Vector,XeGPU}`, `Conversion` and `Transforms` give the same results as before.

</details>
