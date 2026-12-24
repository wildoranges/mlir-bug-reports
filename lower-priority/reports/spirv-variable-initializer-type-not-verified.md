> Draft, not filed. I do not plan to file it unless someone asks. F270.
> Before filing, read PR #231658 again: it is open and changes the same verifier. As of 2026-12-22 it does not cover either case.

# [fuzzer-found][mlir][spirv] The verifiers of spirv.GlobalVariable and spirv.Variable accept an initializer of the wrong type

## LLVM version and environment

- Commit: `4c1d8c919dca9542fa703245445f8c8523a44d61` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`global.mlir`:
```mlir
spirv.module Logical GLSL450 requires #spirv.vce<v1.0, [Shader], []> {
  spirv.SpecConstant @sc = 1 : i32
  spirv.GlobalVariable @var initializer(@sc) : !spirv.ptr<f32, Private>
}
```

`local.mlir` (generic form, because the custom form does not print the type of the initializer):
```mlir
func.func @f() {
  %0 = spirv.Constant 4.0 : f32
  %1 = "spirv.Variable"(%0) <{storage_class = #spirv.storage_class<Function>}> : (f32) -> !spirv.ptr<i32, Function>
  return
}
```

Commands:
```console
$ mlir-opt global.mlir
$ mlir-opt local.mlir
$ mlir-opt local.mlir | mlir-opt
$ mlir-translate --no-implicit-module --serialize-spirv global.mlir -o global.spv
```

I ran these commands on the commit above. The inputs are hand-written and are invalid SPIR-V. I found no conversion that produces them.

## Expected behaviour

The verifiers should reject both inputs. The SPIR-V specification says for `OpVariable`: "Initializer must have the same type as the type pointed to by Result Type", and the descriptions of both ops say the same (`SPIRVStructureOps.td`, `SPIRVMemoryOps.td`).

## Actual behaviour

Both inputs verify. `global.mlir` is also serialized without an error; in the binary, the variable points to one type id and the initializer has another one. `spirv-val` has a check for this ("Initializer type must match the data type"), but I did not have it to run it.

For `spirv.Variable`, `mlir-opt` prints text that it cannot read back:

```console
$ mlir-opt local.mlir | mlir-opt
<stdin>:4:30: error: use of value '%cst_f32' expects different type than prior uses: 'i32' vs 'f32'
    %0 = spirv.Variable init(%cst_f32) : !spirv.ptr<i32, Function>
                             ^
```

An array of three `i8` as the initializer of an array of four is accepted too, and so is an `f32` initializer for `data_type(i32)` on an untyped pointer.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `GlobalVariableOp verify`, `spirv.Variable initializer`, `Initializer type must match spirv` on 2026-12-22; no report of this bug found.
- PR #231658 (open) adds a type check, but only for the constants that it allows as an attribute. An initializer that is a symbol is still not compared, and `spirv.Variable` is not changed.
- PR #247658 (open) has this check for its new op, `spirv.KHR.UntypedVariable`.
- PR #164974 made the verifier reject another variable as the initializer, because `spirv-val` complained with the message quoted above.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`GlobalVariableOp::verifySymbolUses` looks at the kind of the op that the symbol names, and not at its type:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/SPIRV/IR/SPIRVOps.cpp#L1620-L1643

`VariableOp::verify` does the same for the operand:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/SPIRV/IR/MemoryOps.cpp#L707-L716

`SpecConstantCompositeOp::verifySymbolUses` in the same file does compare the types of its constituents:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/SPIRV/IR/SPIRVOps.cpp#L2235-L2238

**Possible fix direction:**

Compare the type of the initializer with the pointee type (or `data_type`) in both places. As a local experiment I added the two comparisons. The inputs above are then rejected, and the tests in `Dialect/SPIRV`, `Target/SPIRV` and `Conversion` still pass (without `spirv-val`).

</details>
