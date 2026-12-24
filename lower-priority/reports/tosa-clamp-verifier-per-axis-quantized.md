> Draft, not filed. I do not plan to file it unless someone asks. F277.
> Lower because it is in the verifier, before any pass runs, and nothing was found that produces a per-axis quantized `tosa.clamp`. Unlike most verifier crashes on this list, the input is valid.

# [fuzzer-found][mlir][tosa] The verifier of tosa.clamp asserts on per-axis quantized types

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`per-axis.mlir`:
```mlir
func.func @test_clamp_quantized(%arg0: tensor<13x21x3x!quant.uniform<i8:f32:2, {1.000000e-01:-127, 1.000000e-01:-127, 1.000000e-01:-127}>>) -> tensor<13x21x3x!quant.uniform<i8:f32:2, {1.000000e-01:-127, 1.000000e-01:-127, 1.000000e-01:-127}>> {
  %0 = tosa.clamp %arg0 min_val(0 : i8) max_val(1 : i8) : (tensor<13x21x3x!quant.uniform<i8:f32:2, {1.000000e-01:-127, 1.000000e-01:-127, 1.000000e-01:-127}>>) -> tensor<13x21x3x!quant.uniform<i8:f32:2, {1.000000e-01:-127, 1.000000e-01:-127, 1.000000e-01:-127}>>
  return %0 : tensor<13x21x3x!quant.uniform<i8:f32:2, {1.000000e-01:-127, 1.000000e-01:-127, 1.000000e-01:-127}>>
}
```

Command:
```console
$ mlir-opt per-axis.mlir
```

No pass is needed. The input is `@test_clamp_quantized` of `mlir/test/Dialect/Tosa/ops.mlir`; I only changed the per-tensor type `!quant.uniform<i8:f32, 1.000000e-01:-127>` to a per-axis one with the same scale and zero point. I ran the command on the commit above.

## Expected behaviour

The op verifies, as it does with the per-tensor type. The type constraint of `tosa.clamp` accepts every quantized type of the right width, and `TosaTypesBase.td` lists int8 as "symmetric per tensor/per channel". Other TOSA ops have tests with per-axis types, for example `tosa.transpose`.

The TOSA specification has no quantized types, neither per-tensor nor per-axis ones; the dialect accepts both. The zero point of -127 is that of the upstream test. The table says "symmetric", but nothing checks the zero point.

## Actual behaviour

```
Types.cpp:125: unsigned int mlir::Type::getIntOrFloatBitWidth() const: Assertion `isIntOrFloat() && "only integers and floats have a bitwidth"' failed.
```

The stack has `mlir::tosa::ClampOp::verify()`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `tosa.clamp per-axis quantized`, `ClampOp verify UniformQuantizedPerAxisType`, `only integers and floats have a bitwidth tosa` on 2026-12-23; no report of this bug found.
- PR #169387 changed the same two places, but kept the condition.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`ClampOp::verify` replaces the element type by its storage type only for `UniformQuantizedType`, which is per-tensor quantization. A `UniformQuantizedPerAxisType` stays, and the verifier then asks it for its bit width:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Tosa/IR/TosaOps.cpp#L1212-L1231

**Possible fix direction:**

Use `getStorageElementTypeOrSelf` of the same file, which handles every `QuantizedType`. As a local experiment I did that. The input then verifies, and the tests in `Dialect/{Arith,Linalg,SparseTensor,Tensor,Tosa,XeGPU}` and `Conversion` still pass. If per-axis types are not meant to be supported here, an error would do as well.

</details>
