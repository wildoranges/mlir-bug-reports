> Draft, not filed. I do not plan to file it unless someone asks. F332.
> Lower because the input is not valid: it should be rejected, and the verifier crashes instead. Nothing was found that produces such an op. For it: the same mistake was fixed upstream in three other verifiers of this file (PRs #158095, #159148 and #228226).

# [fuzzer-found][mlir][openacc] Four OpenACC verifiers crash when an operand is a block argument (acc.parallel, acc.serial, acc.kernels, acc.loop, acc.enter_data, acc.update)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`parallel.mlir`:
```mlir
func.func @f(%a: memref<10xf32>) {
  acc.parallel dataOperands(%a : memref<10xf32>) {
    acc.yield
  }
  return
}
```

`firstprivate.mlir`:
```mlir
func.func @f(%a: memref<10xf32>) {
  acc.serial firstprivate(%a : memref<10xf32>) {
    acc.yield
  }
  return
}
```

`enter_data.mlir`:
```mlir
func.func @f(%a: memref<10xf32>) {
  acc.enter_data dataOperands(%a : memref<10xf32>)
  return
}
```

`update.mlir`:
```mlir
func.func @f(%a: memref<10xf32>) {
  acc.update dataOperands(%a : memref<10xf32>)
  return
}
```

Commands:
```console
$ mlir-opt parallel.mlir
$ mlir-opt firstprivate.mlir
$ mlir-opt enter_data.mlir
$ mlir-opt update.mlir
```

No pass is needed. The inputs follow `mlir/test/Dialect/OpenACC/invalid.mlir`, where the operand is the result of a `memref.alloc`. I ran the commands on the commit above.

## Expected behaviour

An error. If the operand is the result of another op, there is one, for example

```
error: expect data entry/exit operation or acc.getdeviceptr as defining op
```

`acc.data` reports this for a block argument too.

## Actual behaviour

All four commands crash with a segmentation fault in `mlir::Operation::getName()`, called from

| Input | Place |
|---|---|
| `parallel.mlir`; `acc.serial` and `acc.kernels` do the same | `checkDataOperands`, `OpenACC.cpp:1786` |
| `firstprivate.mlir`; `private` and `reduction` of `acc.serial` and `firstprivate` of `acc.loop` do the same | `checkPrivateOperands`, `OpenACC.cpp:1802` |
| `enter_data.mlir` | `acc::EnterDataOp::verify`, `OpenACC.cpp:4227` |
| `update.mlir` | `acc::UpdateOp::verify`, `OpenACC.cpp:4963` |

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `openacc verifier crash block argument`, `checkDataOperands`, `acc.enter_data getDefiningOp`, `acc verifier "as defining op"` on 2026-12-23; no report of this bug found.
- The same mistake was fixed for `acc.declare_enter` (PR #158095), `acc.data` (PR #159148) and `acc.host_data` (#226641, PR #228226, merged 2026-10-02).

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The verifiers call `isa` on `operand.getDefiningOp()`, which is null for a block argument:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/OpenACC/IR/OpenACC.cpp#L1781-L1804

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/OpenACC/IR/OpenACC.cpp#L4226-L4229

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/OpenACC/IR/OpenACC.cpp#L4962-L4966

**Possible fix direction:**

Use `isa_and_present` in the four places. As a local experiment I did that. The four inputs are then rejected with the existing errors, and the upstream tests in `Dialect/{Arith,Linalg,LLVMIR,MemRef,OpenACC,SPIRV,Tensor,Tosa,Vector}`, `Conversion` and `Target` give the same results as before.

</details>
