> **Draft note (delete before filing).** Draft, not filed. F643, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: custom assembly round-trip silently drops the inherent `do_not_inline` (`noinline`) attribute on an unmodified upstream test (`@do_not_inline` in `mlir/test/Target/Cpp/expressions.mlir`), changing the C++ code emitted by `mlir-translate --mlir-to-cpp` and breaking the test's FileCheck expectations. Regression from PR #155641. Caveats: the computed C++ value is unchanged (only a local variable binding is dropped), no upstream pass creates an `emitc.expression` with `do_not_inline = true`, and generic form, bytecode, and direct translation are unaffected.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][emitc] emitc.expression custom assembly printer omits noinline, silently dropping do_not_inline on text round-trip

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`noinline.mlir` (verbatim `@do_not_inline` from `mlir/test/Target/Cpp/expressions.mlir:82-89`):
```mlir
func.func @do_not_inline(%arg0: i32, %arg1: i32, %arg2 : i32) -> i32 {
  %e = emitc.expression %arg0, %arg1, %arg2 noinline : (i32, i32, i32) -> i32 {
    %a = emitc.add %arg0, %arg1 : (i32, i32) -> i32
    %b = emitc.mul %a, %arg2 : (i32, i32) -> i32
    emitc.yield %b : i32
  }
  return %e : i32
}
```

Commands:
```console
$ mlir-opt noinline.mlir
$ mlir-translate --mlir-to-cpp noinline.mlir
$ mlir-opt noinline.mlir | mlir-translate --mlir-to-cpp
```

Caveats:
- This is a custom printer/parser round-trip bug rather than a pass bug; it occurs with no passes at all.
- The computed C++ return value of this function is unchanged—only the emitted C++ structure changes (dropping the local variable definition that `noinline` requests).
- No upstream conversion pass sets `do_not_inline = true` (`SCFToEmitC.cpp:491` and `ArithToEmitC.cpp:620` pass `false`; `EmitC/Transforms/Transforms.cpp:94` and `EmitC.cpp:432` only preserve it from an existing op).
- Only custom text assembly loses the attribute: `--mlir-print-op-generic | mlir-translate --mlir-to-cpp`, `--emit-bytecode | mlir-translate --mlir-to-cpp`, and direct `mlir-translate --mlir-to-cpp` all preserve `do_not_inline`.

## Expected behaviour

`mlir-opt noinline.mlir` should preserve `noinline` in the printed custom assembly:
```mlir
%0 = emitc.expression %arg0, %arg1, %arg2 noinline : (i32, i32, i32) -> i32 {
```
so that `mlir-opt noinline.mlir | mlir-translate --mlir-to-cpp` emits the same C++ as direct `mlir-translate --mlir-to-cpp noinline.mlir` (and matches the `CHECK` lines in `mlir/test/Target/Cpp/expressions.mlir:71-80`):
```cpp
int32_t do_not_inline(int32_t v1, int32_t v2, int32_t v3) {
  int32_t v4 = (v1 + v2) * v3;
  return v4;
}
```

## Actual behaviour

`mlir-opt noinline.mlir` exits 0 and silently omits `noinline`:
```mlir
module {
  func.func @do_not_inline(%arg0: i32, %arg1: i32, %arg2: i32) -> i32 {
    %0 = emitc.expression %arg0, %arg1, %arg2 : (i32, i32, i32) -> i32 {
      %1 = add %arg0, %arg1 : (i32, i32) -> i32
      %2 = mul %1, %arg2 : (i32, i32) -> i32
      yield %2 : i32
    }
    return %0 : i32
  }
}
```

Comparing generic form before (`<`) and after (`>`) printing and re-parsing confirms `<{do_not_inline}>` is lost:
```diff
4c4
<     %0 = "emitc.expression"(%arg0, %arg1, %arg2) <{do_not_inline}> ({
---
>     %0 = "emitc.expression"(%arg0, %arg1, %arg2) ({
```

Piping through `mlir-opt` before `mlir-translate --mlir-to-cpp` therefore changes the generated C++ and inlines the expression:
```cpp
int32_t do_not_inline(int32_t v1, int32_t v2, int32_t v3) {
  return (v1 + v2) * v3;
}
```

Direct `mlir-translate --mlir-to-cpp noinline.mlir`, `mlir-opt --mlir-print-op-generic noinline.mlir | mlir-translate --mlir-to-cpp`, and `mlir-opt --emit-bytecode noinline.mlir | mlir-translate --mlir-to-cpp` all emit `int32_t v4 = (v1 + v2) * v3; return v4;`. Note that `mlir-opt --verify-roundtrip noinline.mlir` also exits 0 (and prints without `noinline`) because `--verify-roundtrip` round-trips through generic/bytecode rather than custom text assembly, and `mlir/test/Dialect/EmitC/ops.mlir:230` round-trips a `noinline` expression without any `CHECK` lines.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Regression origin and related history:
  - PR #155641 (merged 2025-09-01) replaced the declarative assembly format (which had ``(`noinline` $do_not_inline^)?``) with custom `ExpressionOp::parse` and `ExpressionOp::print`, keeping `noinline` in `parse` but omitting it in `print`.
  - Issue #172952 (closed 2026-01-27, fixed by PR #178382) fixed another custom-printer regression from #155641 (recurring operands) in the same function without restoring `noinline`.
- Deduplication check: searched `llvm/llvm-project` issues and PRs for `emitc expression noinline` and checked commits to `mlir/lib/Dialect/EmitC/IR/EmitC.cpp` since 2026-12-12 on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`ExpressionOp::parse` parses the optional `noinline` keyword and attaches `do_not_inline`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/EmitC/IR/EmitC.cpp#L481-L488

However, `ExpressionOp::print` prints ` : ` immediately after the operands and never checks `getDoNotInline()`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/EmitC/IR/EmitC.cpp#L529-L543

`TranslateToCpp` consults `expressionOp.getDoNotInline()` to decide whether to bind the expression to a local C++ variable (as documented in `EmitC.td:621-624`):

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Target/Cpp/TranslateToCpp.cpp#L355-L357
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/EmitC/IR/EmitC.td#L621-L628

Meanwhile, the round-trip test in `mlir/test/Dialect/EmitC/ops.mlir:230` has no `CHECK` verifying that `noinline` survives printing:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/test/Dialect/EmitC/ops.mlir#L224-L239

**Possible fix direction (not tried):**

In `emitc::ExpressionOp::print` (`EmitC.cpp:532-533`), print ` noinline` after `p.printOperands(operands)` when `getDoNotInline()` is set (handling the 0-operand spacing carefully so `emitc.expression noinline : () -> ...` parses cleanly), and add `CHECK` lines to `@test_expression` in `mlir/test/Dialect/EmitC/ops.mlir`.

</details>
