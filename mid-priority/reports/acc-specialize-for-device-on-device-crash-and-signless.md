> **Draft note (delete before filing).** Draft, not filed. F149, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: regression from #240227 in a registered pass, with both an assertion failure (default empty `the-device-types`) and invalid IR (signed/unsigned integer device type allowed by `acc.on_device`). No upstream pipeline currently runs `acc-specialize-for-device`, and the inputs are adapted from its upstream test file.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][OpenACC] acc-specialize-for-device asserts on non-constant acc.on_device with empty the-device-types and emits invalid arith ops for signed/unsigned integer types

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

### Case 1: Crash when `the-device-types` is empty (the default)

`on-device-empty.mlir`:
```mlir
acc.routine @r func(@on_device_dynamic) seq
func.func @on_device_dynamic(%dev: i32) -> i1
    attributes {acc.specialized_routine = #acc.specialized_routine<@r, <seq>, "on_device_dynamic">} {
  %res = acc.on_device %dev : i32 -> i1
  return %res : i1
}
```

Command:
```console
$ mlir-opt on-device-empty.mlir --acc-specialize-for-device
```

The same assertion also triggers when a non-constant `acc.on_device` appears inside `acc.parallel` in a regular function.

### Case 2: Invalid IR for signed/unsigned integer device types (`si32`, `ui32`)

`on-device-si32.mlir`:
```mlir
acc.routine @r func(@on_device_si32) seq
func.func @on_device_si32(%dev: si32) -> i1
    attributes {acc.specialized_routine = #acc.specialized_routine<@r, <seq>, "on_device_si32">} {
  %res = acc.on_device %dev : si32 -> i1
  return %res : i1
}
```

Command:
```console
$ mlir-opt on-device-si32.mlir --acc-specialize-for-device=the-device-types=3
```

Both inputs are adapted from `@fold_on_device_host` in `mlir/test/Dialect/OpenACC/acc-specialize-for-device.mlir` by making the `acc.on_device` operand a function argument (with `i32` in Case 1 and `si32` in Case 2). Both inputs verify cleanly with `mlir-opt -o /dev/null`.

## Expected behaviour

- In Case 1, when `the-device-types` is empty, a non-constant `acc.on_device` should either fold to `arith.constant false` (matching the constant-operand branch, which folds `%c3 = arith.constant 3 : i32; acc.on_device %c3 : i32 -> i1` to `arith.constant false` under `--acc-specialize-for-device` with no options) or leave the op untouched / emit a clean diagnostic, rather than aborting.
- In Case 2, `acc.on_device` accepts `IntOrIndex` (including `si32` and `ui32`), so the pattern should either handle non-signless integer operands (or decline to match them), rather than emitting verifier-invalid `arith.constant` and `arith.cmpi` operations. Controls with `i32` and `index` operands succeed under `--acc-specialize-for-device=the-device-types=3`.

## Actual behaviour

### Case 1

```
ACCSpecializeForDevice.cpp:122: virtual LogicalResult (anonymous namespace)::FoldAccOnDeviceOpConversion::matchAndRewrite(acc::OnDeviceOp, PatternRewriter &) const: Assertion `result && "At least one device type expected."' failed.
```

The process aborts with exit code 134.

### Case 2

```
on-device-si32.mlir:4:10: error: 'arith.constant' op integer return type must be signless
  %res = acc.on_device %dev : si32 -> i1
         ^
on-device-si32.mlir:4:10: note: see current operation: %0 = "arith.constant"() <{value = 3 : si32}> : () -> si32
```

The same error occurs for `ui32`. With `--verify-each=false`, the pass succeeds and emits both invalid `arith.constant` and invalid `arith.cmpi` operations:

```mlir
%0 = "arith.constant"() <{value = 3 : si32}> : () -> si32
%1 = "arith.cmpi"(%arg0, %0) <{predicate = 0 : i64}> : (si32, si32) -> i1
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `FoldAccOnDeviceOpConversion` and `acc-specialize-for-device on_device`, and checked commits to `mlir/lib/Dialect/OpenACC/Transforms/ACCSpecializeForDevice.cpp` since 2026-11-16 on 2026-12-29; no report of this bug found.
- Regressed by PR #240227 (merged 2026-11-10), which added the non-constant lowering path in `FoldAccOnDeviceOpConversion`.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`FoldAccOnDeviceOpConversion::matchAndRewrite` handles the constant case even when `theDeviceTypes` is empty (`theDeviceTypes.contains(...)` returns `false`), but for a non-constant `deviceType` it loops over `theDeviceTypes` and asserts that `result` is non-null:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/OpenACC/Transforms/ACCSpecializeForDevice.cpp#L96-L125

In the same loop (lines 112–116), it passes `deviceType.getType()` directly to `arith::ConstantOp::create` and `arith::CmpIOp::create`. `acc.on_device` declares `$deviceType` as `IntOrIndex`, which permits signed and unsigned integers (`si*`, `ui*`), whereas `arith.constant` and `arith.cmpi` require signless integer (or `index`) types:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/OpenACC/OpenACCOps.td#L3908-L3930

`AccTheDeviceTypesOption` has no default elements, so running `--acc-specialize-for-device` with default options leaves `theDeviceTypes` empty:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/OpenACC/Transforms/Passes.td#L40-L44

**Possible fix direction (not tried):**

1. When `theDeviceTypes.empty()`, replace `op` with `arith.constant false` (consistent with the constant-operand branch) or return `failure()`.
2. Before building `arith::ConstantOp` and `arith::CmpIOp`, check `deviceType.getType().isSignlessIntOrIndex()` (returning `failure()` otherwise, or bitcasting/narrowing if `acc.on_device` is restricted to signless integers in ODS).

</details>
