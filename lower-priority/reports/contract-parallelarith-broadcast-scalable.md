> Draft, not filed. I do not plan to file it unless someone asks. F328.
> Lower because `parallelarith` is not the default lowering, and no pipeline was found that uses it on scalable vectors: ArmSVE and ArmSME use other lowerings, and IREE uses it only for SPIR-V, which has no scalable vectors. The result is an error or a crash, not a silent wrong value.
> The verifier of `llvm.intr.fmuladd` accepts a mix of fixed-length and scalable vectors. That is a second bug, F359 ([draft](same-operands-and-result-type-scalable-vectors.md)); this report only mentions it.

# [fuzzer-found][mlir][vector] Lowering vector.contract with parallelarith broadcasts to a fixed-length vector when the missing dimension is scalable (invalid IR; mlir-translate asserts)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`contract.mlir`:
```mlir
func.func @contract(%a: vector<1x1xf32>, %b: vector<1x1x[4]xf32>, %acc: vector<[4]xf32>) -> vector<[4]xf32> {
  %0 = vector.contract {
      indexing_maps = [affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d1, d2, d0)>, affine_map<(d0, d1, d2) -> (d0)>],
      iterator_types = ["parallel", "reduction", "reduction"], kind = #vector.kind<add>
    } %a, %b, %acc : vector<1x1xf32>, vector<1x1x[4]xf32> into vector<[4]xf32>
  return %0 : vector<[4]xf32>
}
```

Commands:
```console
$ mlir-opt contract.mlir --convert-vector-to-llvm=vector-contract-lowering=parallelarith
$ mlir-opt contract.mlir --convert-vector-to-llvm=vector-contract-lowering=parallelarith \
    --convert-func-to-llvm --convert-arith-to-llvm --convert-ub-to-llvm --reconcile-unrealized-casts \
  | mlir-translate --mlir-to-llvmir
```

This is `@parallel_contract_lowering_broadcast` of `mlir/test/Dialect/Vector/vector-contract-to-parallel-arith-transforms.mlir`; I only changed the parallel dimension from `4` to `[4]`, in all operands and the result, and the names. I ran the commands on the commit above.

## Expected behaviour

The missing dimension is added as `[4]`, or the pattern does not match, as the other lowerings of `vector.contract` do for scalable dimensions that they do not support.

## Actual behaviour

The first command succeeds, but one operand and the result are fixed-length:

```mlir
%34 = llvm.intr.fmuladd(%32, %33, %arg2) : (vector<4xf32>, vector<[4]xf32>, vector<[4]xf32>) -> vector<4xf32>
```

The second one aborts in `mlir-translate`:

```
llvm/lib/IR/Instructions.cpp:823: void llvm::CallInst::init(FunctionType *, Value *, ArrayRef<Value *>, ArrayRef<OperandBundleDef>, const Twine &): Assertion `(i >= FTy->getNumParams() || FTy->getParamType(i) == Args[i]->getType()) && "Calling a function with a bad signature!"' failed.
```

With `i32` in place of `f32`, the first command fails: `'arith.muli' op all non-scalar operands/results must have the same shape and base type`. If the pattern runs through `transform.apply_patterns.vector.lower_contraction`, the verifier of `vector.fma` reports it.

If the right-hand side is the operand without the dimension, the same happens with the operands swapped.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ContractOpToElementwise`, `vector.contract parallelarith scalable`, `Calling a function with a bad signature scalable mlir` on 2026-12-23; no report of this bug found.
- The same omission was fixed for other lowerings of `vector.contract`: PR #224793 (dot) and PR #226024 (matmul). Both make the pattern not match.
- PR #252294 (merged 2026-12-15) made the verifier of `vector.contract` stricter. The commit above has it, and it accepts this input.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`ContractOpToElementwise` takes only the size of the missing dimension from the result type and builds the type of the `vector.broadcast` without scalable flags, for both operands:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/LowerVectorContract.cpp#L840-L871

The verifier of `llvm.intr.fmuladd` does not notice the mix, because `verifyCompatibleShape` for two types compares only the shapes:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/IR/TypeUtilities.cpp#L77-L91

**Possible fix direction:**

Collect the scalable flags together with the sizes and pass them to `VectorType::get`, or do not match if a dimension to be added is scalable. As a local experiment I did the first. The IR is then valid, but the `vector.broadcast` to a vector with a scalable leading dimension is not lowered to LLVM, so not matching may be the better choice. The upstream tests in `Dialect/{Arith,Linalg,LLVMIR,MemRef,OpenACC,SPIRV,Tensor,Tosa,Vector}`, `Conversion` and `Target` give the same results as before.

</details>
