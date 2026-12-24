> Draft, not filed. I do not plan to file it unless someone asks. F311.
> Lower, although [F190](../../high-priority/reports/tosa-gather-lowering-dynamic-sizes-from-operands.md) is the same mistake in another op: `tosa-infer-shapes` removes the mismatch, the default `--tosa-to-linalg-pipeline` and IREE run it first, and IREE compiles a program with this op. No other path was found.

# [fuzzer-found][mlir][tosa] tosa-to-linalg takes the dynamic sizes for tosa.table from the input but the shape from the result (invalid tensor.empty when the result type is more dynamic)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`table.mlir`:
```mlir
func.func @test_table(%arg0 : tensor<4x5xi16>, %arg1 : tensor<513xi16>) -> () {
  %0 = tosa.table %arg0, %arg1 : (tensor<4x5xi16>, tensor<513xi16>) -> tensor<?x?xi32>
  return
}
```

Command:
```console
$ mlir-opt table.mlir --pass-pipeline='builtin.module(func.func(tosa-to-linalg))'
```

This is `@test_table` of `mlir/test/Dialect/Tosa/invalid_extension.mlir`, unmodified. That test is about a missing extension, not about shapes, and does not run this pass. I ran the command on the commit above.

## Expected behaviour

The op is lowered, as it is with `tensor<4x5xi32>` as the result type. The verifier of `tosa.table` allows a result that is more dynamic than the input.

## Actual behaviour

```
table.mlir:2:8: error: 'tensor.empty' op incorrect number of dynamic sizes, has 0, expected 2
```

With `--tosa-infer-shapes` before it, the command succeeds.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `tosa.table tosa-to-linalg`, `TableConverter TosaToLinalg`, `tosa.table dynamic` on 2026-12-23; no report of this bug found.
- #254412 is the same mistake in the lowering of `tosa.gather`. PR #255647 (open since 2026-12-23) fixes it there and does not change this one.
- #103086 (fixed) was a crash in the same loop when the ranks differ. The verifier rejects that now.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`TableConverter` collects the sizes for the dimensions that are dynamic in the **input**, and then creates the `tensor.empty` with the shape of the **result**:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp#L3092-L3103

**Possible fix direction:**

Collect the sizes for the dimensions that are dynamic in the result. As a local experiment I did that. The input is then lowered, and the tests in `Dialect/{Affine,Arith,Func,GPU,Linalg,MemRef,SCF,SparseTensor,SPIRV,Tensor,Tosa,Vector,XeGPU}`, `Conversion` and `Transforms` give the same results as before.

</details>
