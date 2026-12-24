> Draft, not filed. I do not plan to file it unless someone asks. F274.
> Lower because the option is off by default and nothing was found that turns it on (IREE, onnx-mlir, torch-mlir, Triton). It is easy to act on: #205063 is the same bug in a neighbouring pass, and it was fixed.

# [fuzzer-found][mlir][tosa] tosa-infer-shapes with convert-function-boundaries removes the result types of function declarations, and doubles those of functions with two returns

## LLVM version and environment

- Commit: `4c1d8c919dca9542fa703245445f8c8523a44d61` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`declaration.mlir`:
```mlir
func.func private @get() -> tensor<4xf32>
```

`call.mlir`:
```mlir
func.func private @get() -> tensor<4xf32>
func.func @main() -> tensor<4xf32> {
  %0 = call @get() : () -> tensor<4xf32>
  %1 = tosa.abs %0 : (tensor<4xf32>) -> tensor<4xf32>
  return %1 : tensor<4xf32>
}
```

`two-returns.mlir`:
```mlir
func.func @two_returns(%c: i1, %a: tensor<4xf32>) -> tensor<4xf32> {
  cf.cond_br %c, ^bb1, ^bb2
^bb1:
  return %a : tensor<4xf32>
^bb2:
  %0 = tosa.abs %a : (tensor<4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}
```

Command, for each file:
```console
$ mlir-opt FILE --pass-pipeline='builtin.module(func.func(tosa-infer-shapes{convert-function-boundaries}))'
```

I ran these commands on the commit above. All types are static, so there is nothing to infer. The option is off by default, and without it the three files are unchanged.

## Expected behaviour

The three files should not change.

## Actual behaviour

The declaration loses its result, and the pass succeeds:

```mlir
module {
  func.func private @get()
}
```

With a caller, or with two returns, the IR is invalid:

```console
$ mlir-opt call.mlir --pass-pipeline='builtin.module(func.func(tosa-infer-shapes{convert-function-boundaries}))'
call.mlir:3:8: error: 'func.call' op incorrect number of results for callee: expected 0, but got 1
  %0 = call @get() : () -> tensor<4xf32>
       ^
$ mlir-opt two-returns.mlir --pass-pipeline='builtin.module(func.func(tosa-infer-shapes{convert-function-boundaries}))'
two-returns.mlir:4:3: error: 'func.return' op has 1 operands, but enclosing function (@two_returns) returns 2
  return %a : tensor<4xf32>
  ^
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `tosa-infer-shapes convert-function-boundaries`, `TosaInferShapes`, `convertFunctionReturnTypes` on 2026-12-22; no report of this bug found.
- PR #178418 added the option.
- Same class: #205063, fixed by PR #205359. `tosa-experimental-input-shape` did not handle declarations; it now keeps their result types.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`convertFunctionReturnTypes` appends the operand types of every `func.return` to one list, and then sets that list as the result types. This is right only when there is exactly one `func.return`:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/Tosa/Transforms/TosaInferShapes.cpp#L382-L422

**Possible fix direction:**

Return early for a declaration, and for several returns either combine the types by position or keep the function type. As a local experiment I made the function return unless there is exactly one `func.return`. The three files are then unchanged, and the tests in `Dialect/Tosa` still pass.

**A related limit of the option:**

The callers are not updated. When the inferred result type differs from the declared one, a function with one return fails as well if it is called in the same module:

```mlir
func.func private @callee(%a: tensor<4xf32>) -> tensor<*xf32> {
  %0 = tosa.log %a : (tensor<4xf32>) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}
func.func @caller(%a: tensor<4xf32>) -> tensor<*xf32> {
  %0 = call @callee(%a) : (tensor<4xf32>) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}
```

```console
error: 'func.call' op result type mismatch at index 0
```

The pass runs on one function at a time, so this may be a known restriction, but the description does not mention it.

</details>
