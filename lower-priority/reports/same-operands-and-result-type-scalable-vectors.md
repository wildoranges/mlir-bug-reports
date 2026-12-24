> Draft, not filed. I do not plan to file it unless someone asks. F359.
> Lower because it is a gap in a verifier: the IR is not valid, and the translation to LLVM IR asserts on it, so it does not end in wrong code. The only pass that was found to write it is `--convert-vector-to-llvm` with `vector-contract-lowering=parallelarith`, which is not the default; that is F328, a bug of its own with a fix of its own.

# [fuzzer-found][mlir] The verifier of SameOperandsAndResultType accepts a mix of fixed-length and scalable vectors (llvm.intr.fmuladd, llvm.fadd; mlir-translate asserts)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`fmuladd.mlir`:
```mlir
llvm.func @fmuladd(%a: vector<4xf32>, %b: vector<[4]xf32>, %c: vector<[4]xf32>) -> vector<4xf32> {
  %0 = llvm.intr.fmuladd(%a, %b, %c) : (vector<4xf32>, vector<[4]xf32>, vector<[4]xf32>) -> vector<4xf32>
  llvm.return %0 : vector<4xf32>
}
```

Commands:
```console
$ mlir-opt fmuladd.mlir
$ mlir-translate --mlir-to-llvmir fmuladd.mlir
```

`fadd.mlir`, in generic form because the short form has only one type:
```mlir
llvm.func @fadd(%a: vector<4xf32>, %b: vector<[4]xf32>) -> vector<4xf32> {
  %0 = "llvm.fadd"(%a, %b) : (vector<4xf32>, vector<[4]xf32>) -> vector<4xf32>
  llvm.return %0 : vector<4xf32>
}
```

```console
$ mlir-opt fadd.mlir | mlir-opt
```

I ran the commands on the commit above.

## Expected behaviour

The verifier rejects both ops, as it does if the second and third operand of `fmuladd.mlir` are `vector<8xf32>`: `'llvm.intr.fmuladd' op requires the same type for all operands and results`. `arith.addf` with the operands of `fadd.mlir` is rejected too, by another trait: `all non-scalar operands/results must have the same shape and base type`.

## Actual behaviour

`mlir-opt` accepts both files. `mlir-translate` asserts on the first one:

```
llvm/lib/IR/Instructions.cpp:823: void llvm::CallInst::init(FunctionType *, Value *, ArrayRef<Value *>, ArrayRef<OperandBundleDef>, const Twine &): Assertion `(i >= FTy->getNumParams() || FTy->getParamType(i) == Args[i]->getType()) && "Calling a function with a bad signature!"' failed.
```

`mlir-opt` prints the second one in a form that it cannot read again:

```
<stdin>:3:27: error: use of value '%arg1' expects different type than prior uses: 'vector<4xf32>' vs 'vector<[4]xf32>'
    %0 = llvm.fadd %arg0, %arg1 : vector<4xf32>
```

An upstream pass writes the first op: `--convert-vector-to-llvm=vector-contract-lowering=parallelarith`, for a `vector.contract` whose missing parallel dimension is scalable. That is a bug of the pass, but because of this one the pass succeeds.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `SameOperandsAndResultType scalable`, `verifyCompatibleShape scalable`, `llvm.intr.fmuladd scalable fixed verifier`, `requires the same type for all operands and results vector`, `mixing scalable and fixed-length vectors verifier mlir` on 2026-12-23; no report of this bug found.
- Commit `71705f531f6e` (2022-02-15, "Disallow casting between scalable and fixed-length vectors") added this check to `verifyCompatibleShapes`, the function for a list of types, but not to `verifyCompatibleShape`, the one for two types.
- #253526 (open) is the same assertion with another cause, the predicate widths of ArmSVE intrinsics.

## AI Declaration

This bug was found by an AI agent that read the code while it drafted reports of other bugs; my automated MLIR testing tool did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`verifySameOperandsAndResultType` compares the element types and then calls `verifyCompatibleShape` for two types:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/IR/Operation.cpp#L1145-L1149

That function compares only the shapes, and the shape of `vector<[4]xf32>` is 4:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/IR/TypeUtilities.cpp#L77-L91

The function for a list of types looks at the scalable flag:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/IR/TypeUtilities.cpp#L129-L141

`SameOperandsAndResultShape` and `Elementwise` use the second one, so ops with one of these traits are not affected, such as those of `arith`. The arithmetic ops and most intrinsics of the LLVM dialect have only `SameOperandsAndResultType`. I ran `llvm.intr.fmuladd` and `llvm.fadd`.

**Possible fix direction:**

Compare `getScalableDims()` in the function for two types if both are vectors. As a local experiment I did that. Both inputs are then rejected, and the pass above fails with an error. The 2,699 upstream tests in `Conversion`, `Dialect`, `Target/LLVMIR`, `IR` and `Transforms` do not change because of it. The function has other callers, which I did not read.

</details>
