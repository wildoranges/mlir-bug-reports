> **Draft note (delete before filing).** F262, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High because two complete upstream pipelines (`--gpu-lower-to-nvvm-pipeline`, `--gpu-lower-to-rocdl-pipeline`) fail on a valid function. No frontend was found that produces a function with a `!gpu.async.token` argument and a converted result; upstream tests contain such functions. Together with F260 it is one of the weaker entries of the list.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][func] convert-func-to-llvm converts func.return inside a func.func that stays unconverted (invalid IR; the default NVVM and ROCDL pipelines fail)

## LLVM version and environment

- Commit: `4c1d8c919dca9542fa703245445f8c8523a44d61` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`repro.mlir` waits for a token and returns its memref argument:
```mlir
func.func @f(%dep: !gpu.async.token, %m: memref<4xf32>) -> memref<4xf32> {
  gpu.wait [%dep]
  return %m : memref<4xf32>
}
```

`tf32.mlir` is `@non_convertible_arg_type` from `mlir/test/Conversion/FuncToLLVM/func-to-llvm.mlir` with a second argument that is returned:
```mlir
func.func @f(%arg0: vector<1xtf32>, %arg1: index) -> index {
  return %arg1 : index
}
```

Commands:
```console
$ mlir-opt repro.mlir --convert-func-to-llvm
$ mlir-opt repro.mlir --gpu-lower-to-nvvm-pipeline
$ mlir-opt repro.mlir --gpu-lower-to-rocdl-pipeline=arch=amdgpu9.42-amd-amdhsa
$ mlir-opt tf32.mlir --convert-func-to-llvm
```

Both inputs verify and meet the "Input invariant" in the description of the pass (no tensors, only 1-D vectors, all blocks reachable). I ran the commands shown here and below on the commit above.

## Expected behaviour

A function whose signature cannot be converted stays a valid `func.func`. The upstream test expects this for `@non_convertible_arg_type`, which returns nothing. `--gpu-to-llvm` converts `!gpu.async.token`, runs later in both pipelines, and converts `repro.mlir` on its own.

## Actual behaviour

The signature stays, but the returned value is converted and `func.return` becomes `llvm.return`:

```console
$ mlir-opt repro.mlir --convert-func-to-llvm
repro.mlir:3:3: error: type of return operand 0 ('!llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>') doesn't match function result type ('memref<4xf32>') in function @f
  return %m : memref<4xf32>
  ^
repro.mlir:3:3: note: see current operation: "llvm.return"(%0) : (!llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>) -> ()
$ mlir-opt repro.mlir --convert-func-to-llvm --verify-each=false
"builtin.module"() ({
  "func.func"() <{function_type = (!gpu.async.token, memref<4xf32>) -> memref<4xf32>, sym_name = "f"}> ({
  ^bb0(%arg0: !gpu.async.token, %arg1: memref<4xf32>):
    %0 = "builtin.unrealized_conversion_cast"(%arg1) : (memref<4xf32>) -> !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    "gpu.wait"(%arg0) : (!gpu.async.token) -> ()
    "llvm.return"(%0) : (!llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>) -> ()
  }) : () -> ()
}) : () -> ()
```

Both pipelines stop with the same error, because they run `--convert-func-to-llvm` before `--gpu-to-llvm`. When the function returns nothing, both succeed.

```console
$ mlir-opt tf32.mlir --convert-func-to-llvm
tf32.mlir:2:3: error: type of return operand 0 ('i64') doesn't match function result type ('index') in function @f
  return %arg1 : index
  ^
tf32.mlir:2:3: note: see current operation: "llvm.return"(%0) : (i64) -> ()
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ReturnOpLowering`, `convert-func-to-llvm llvm.return func.func`, `convert-func-to-llvm gpu.async.token`, `gpu-lower-to-nvvm-pipeline return operand type` on 2026-12-22; no report of this bug found.
- PR #184778 (closed, RFC to allow only `func.return` in `func.func`) contained a check for this place. The report here is not about `llvm.return` in `func.func`, which the verifier accepts, but about the changed type of the returned value.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The pattern looks up the parent `llvm.func` but does not check that there is one:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Conversion/FuncToLLVM/FuncToLLVM.cpp#L768-L770

With several results, the values are packed into one struct, and the verifier reports the number of operands instead of the type.

**Possible fix direction (hypothesis):**

Return `failure()` when the parent is not an `llvm.func`. Two upstream tests expect `llvm.return` in an unconverted function that returns nothing (`@non_convertible_arg_type` in `func-to-llvm.mlir`, `@unranked_memref` in `func-memref-return.mlir`), so their CHECK lines would change to `func.return`.

</details>
