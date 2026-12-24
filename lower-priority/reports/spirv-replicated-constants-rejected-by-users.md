> Draft, not filed. I do not plan to file it unless someone asks. F271.
> No pipeline in upstream or IREE runs this pass.

# [fuzzer-found][mlir][spirv] spirv-promote-to-replicated-constants produces invalid IR when the constant has users that do not accept the replicate ops

## LLVM version and environment

- Commit: `4c1d8c919dca9542fa703245445f8c8523a44d61` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`referenceof.mlir`:
```mlir
spirv.module Logical GLSL450 requires #spirv.vce<v1.0, [Shader, ReplicatedCompositesEXT], [SPV_EXT_replicated_composites]> {
  spirv.SpecConstant @c = -5 : i32
  spirv.SpecConstantComposite @cc (@c, @c) : !spirv.array<2 x i32>
  spirv.func @f() -> !spirv.array<2 x i32> "None" {
    %0 = spirv.mlir.referenceof @cc : !spirv.array<2 x i32>
    spirv.ReturnValue %0 : !spirv.array<2 x i32>
  }
}
```

`variable.mlir`, in the same kind of module:
```mlir
  spirv.func @f() "None" {
    %0 = spirv.Constant dense<0.0> : vector<2xf32>
    %1 = spirv.Variable init(%0) : !spirv.ptr<vector<2xf32>, Function>
    spirv.Return
  }
```

`global.mlir`:
```mlir
  spirv.SpecConstant @c = -5 : i32
  spirv.SpecConstantComposite @cc (@c, @c) : !spirv.array<2 x i32>
  spirv.GlobalVariable @g initializer(@cc) : !spirv.ptr<!spirv.array<2 x i32>, Private>
```

`nested.mlir`:
```mlir
  spirv.SpecConstant @c = 1.5 : f32
  spirv.SpecConstant @d = 2.5 : f32
  spirv.SpecConstantComposite @v (@c, @d) : vector<2xf32>
  spirv.SpecConstantComposite @a (@v, @v) : !spirv.array<2 x vector<2xf32>>
```

Command, for each file:
```console
$ mlir-opt FILE --spirv-promote-to-replicated-constants
```

The inputs verify. The first module of `mlir/test/Target/SPIRV/spec-constant.mlir`, unmodified, fails in the same way as input of this pass.

I ran these commands on the commit above.

## Expected behaviour

The pass should produce valid IR: the replicate ops represent constant instructions, and SPIR-V allows a constant in all of these places. Where the dialect cannot represent the result, the pass should leave the constant alone.

## Actual behaviour

```console
$ mlir-opt referenceof.mlir --spirv-promote-to-replicated-constants
referenceof.mlir:5:10: error: 'spirv.mlir.referenceof' op expected spirv.SpecConstant or spirv.SpecConstantComposite symbol
    %0 = spirv.mlir.referenceof @cc : !spirv.array<2 x i32>
         ^
referenceof.mlir:5:10: note: see current operation: %0 = "spirv.mlir.referenceof"() <{spec_const = @cc}> : () -> !spirv.array<2 x i32>
$ mlir-opt variable.mlir --spirv-promote-to-replicated-constants
error: 'spirv.Variable' op initializer must be the result of a constant or spirv.GlobalVariable op
$ mlir-opt global.mlir --spirv-promote-to-replicated-constants
error: 'spirv.GlobalVariable' op initializer must be result of a spirv.SpecConstant or spirv.SpecConstantCompositeOp op
$ mlir-opt nested.mlir --spirv-promote-to-replicated-constants
error: constituent is not a spec constant
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `spirv-promote-to-replicated-constants`, `SpecConstantCompositeReplicate`, `ConvertToReplicatedConstantComposite` on 2026-12-22; no report of this bug found.
- PR #147067 added the two ops, and PR #148910 this pass. PR #244375 made the deserializer report constituents that the replicate op cannot represent, which is the case of `nested.mlir`.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The pass replaces every splat composite and does not look at its users, or at whether the constituent is itself a composite:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/SPIRV/Transforms/ConvertToReplicatedConstantCompositePass.cpp#L71-L116

Three verifiers do not know the new ops: `ReferenceOfOp::verifySymbolUses`, `GlobalVariableOp::verifySymbolUses` and `VariableOp::verify`.

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/SPIRV/IR/SPIRVOps.cpp#L2015-L2039
https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/SPIRV/IR/SPIRVOps.cpp#L1620-L1643
https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/SPIRV/IR/MemoryOps.cpp#L707-L716

For the first one, the deserializer shows that the combination is intended. It creates a `spirv.mlir.referenceof` of a `spirv.EXT.SpecConstantCompositeReplicate`, and the verifier then rejects it. A module that is written by hand with the two ops is rejected without any pass.

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Target/SPIRV/Deserialization/DeserializeOps.cpp#L89-L96

**Possible fix direction:**

Accept the replicate ops in the three verifiers, and do not rewrite a composite whose constituent is not a `spirv.SpecConstant`. As a local experiment I made these changes. The four inputs then pass, and the tests in `Dialect/SPIRV` and `Target/SPIRV` still pass (without `spirv-val`). The deserializer does not accept a replicated constant as the initializer of a global variable either ("used as initializer"); I did not change that.

For `spirv.Variable`, the check of the defining op could also be removed. PR #214408 did that for the cluster size operand of the GroupNonUniform ops, because it follows the def-use chain.

</details>
