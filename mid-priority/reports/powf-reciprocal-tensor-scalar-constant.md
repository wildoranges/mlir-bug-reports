> **Draft note (delete before filing).** Draft, not filed. F408, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: an upstream pass that a real pipeline runs writes invalid IR for valid input, and only the producer is missing. Against it: a clean error; I found no producer that feeds tensors to it. `--gpu-lower-to-xevm-pipeline` runs the pass on GPU modules and has no bufferization step.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][math] The strength reductions of math.powf, math.fpowi and math.ipowi use a scalar constant for tensor operands (invalid IR)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`negative.mlir`:
```mlir
func.func @math_fpowi_neg_odd_power(%0 : tensor<8xf32>) -> tensor<8xf32> {
  %1 = arith.constant dense<-3> : tensor<8xi64>
  %2 = math.fpowi %0, %1 : tensor<8xf32>, tensor<8xi64>
  return %2 : tensor<8xf32>
}
```

`zero.mlir`:
```mlir
func.func @fpowi_zero_exp(%x: tensor<4xf32>) -> tensor<4xf32> {
  %c = arith.constant dense<0> : tensor<4xi32>
  %0 = math.fpowi %x, %c : tensor<4xf32>, tensor<4xi32>
  return %0 : tensor<4xf32>
}
```

Commands:
```console
$ mlir-opt negative.mlir --convert-math-to-xevm
$ mlir-opt zero.mlir --convert-math-to-xevm
```

`@math_fpowi_neg_odd_power` is a function of `mlir/test/Dialect/Math/expand-math.mlir`, unmodified. That test runs `--math-expand-ops`, which handles it. `@fpowi_zero_exp` is the vector half of the function of that name in `mlir/test/Dialect/Math/algebraic-simplification.mlir`, with `tensor` instead of `vector`. The pass of the second test, `--test-math-algebraic-simplification`, gives the same errors for these inputs.

## Expected behaviour

The operations become `1 / (x * x * x)` and a constant 1 of the type `tensor<4xf32>`, or they stay as they are. On vectors these rewrites work: the constant is broadcast first. On tensors, the rewrite of `math.powf` for the exponent 2 works.

## Actual behaviour

The first command prints:
```
negative.mlir:3:8: error: 'arith.divf' op requires the same type for all operands and results
  %2 = math.fpowi %0, %1 : tensor<8xf32>, tensor<8xi64>
       ^
negative.mlir:3:8: note: see current operation: %3 = "arith.divf"(%0, %2) <{fastmath = #arith.fastmath<none>}> : (f32, tensor<8xf32>) -> f32
```

The second command prints:
```
zero.mlir:4:3: error: type of return operand 0 ('f32') doesn't match function result type ('tensor<4xf32>') in function @fpowi_zero_exp
  return %0 : tensor<4xf32>
  ^
zero.mlir:4:3: note: see current operation: "func.return"(%0) : (f32) -> ()
```

`math.powf` with the exponent -1 and `math.fpowi` with the exponents -1, -4 and -8 fail like the first one, and `math.ipowi` with the exponent 0 like the second one.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `math.powf tensor "requires the same type for all operands and results"`, `algebraic simplification tensor broadcast powf`, `PowIStrengthReduction`, `PowFStrengthReduction`, `convert-math-to-xevm tensor` on 2026-12-28; no report of this bug found.
- #237513, #230271 and #188955 fixed other bugs in `PowIStrengthReduction`. They do not concern tensors.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The helper `bcast` broadcasts the constant only for a `VectorType` and returns the scalar for every other type. The constants of the exponent are matched for tensors, too.

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Math/Transforms/AlgebraicSimplification.cpp#L68-L73

`PowIStrengthReduction` has a second copy of it:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Math/Transforms/AlgebraicSimplification.cpp#L191-L196

**Possible fix direction (hypothesis, not compiled):**

For a tensor type with a static shape, create the constant as a splat of that type. For `math.fpowi` the base and the result can have dynamic dimensions while the exponent is a static splat; decline the rewrite in that case.

</details>
