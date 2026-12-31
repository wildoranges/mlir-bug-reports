> **Draft note (delete before filing).** Draft, not filed. F045, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `--convert-vector-to-gpu` silently drops the `unsigned` (`unsignedCmp`) flag when rebuilding `scf.for`, causing a miscompile confirmed by execution (`0` iterations without the pass vs. `6` iterations with it). No producer was found: upstream MLIR and IREE only propagate `unsignedCmp` on existing loops and nothing was found that sets `unsigned` on an `scf.for` reaching `convert-vector-to-gpu`.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][VectorToGPU] replaceForOpWithNewSignature rebuilds scf.for without unsignedCmp, miscompiling unsigned loops

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`unsigned-for.mlir`:
```mlir
func.func @loop(%v: vector<2x2xf16>) -> i32 {
  %lb = arith.constant -1 : index
  %ub = arith.constant 5 : index
  %st = arith.constant 1 : index
  %c0 = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %r:2 = scf.for unsigned %iv = %lb to %ub step %st iter_args(%acc = %v, %cnt = %c0) -> (vector<2x2xf16>, i32) {
    %m = arith.addf %acc, %acc : vector<2x2xf16>
    %c = arith.addi %cnt, %one : i32
    scf.yield %m, %c : vector<2x2xf16>, i32
  }
  return %r#1 : i32
}

func.func @main() {
  %v = arith.constant dense<1.0> : vector<2x2xf16>
  %r = call @loop(%v) : (vector<2x2xf16>) -> i32
  vector.print %r : i32
  return
}
```

IR inspection command:
```console
$ mlir-opt unsigned-for.mlir --convert-vector-to-gpu
```

Execution commands (`$LLVM_BUILD` is the LLVM/MLIR build directory):
```console
$ mlir-opt unsigned-for.mlir \
    '--pass-pipeline=builtin.module(func.func(convert-scf-to-cf,convert-vector-to-llvm),convert-func-to-llvm,convert-arith-to-llvm,convert-cf-to-llvm,reconcile-unrealized-casts)' \
  | mlir-runner -e main -entry-point-result=void -shared-libs=$LLVM_BUILD/lib/libmlir_runner_utils.so,$LLVM_BUILD/lib/libmlir_c_runner_utils.so
$ mlir-opt unsigned-for.mlir \
    '--pass-pipeline=builtin.module(func.func(convert-vector-to-gpu,convert-scf-to-cf,convert-vector-to-llvm),convert-func-to-llvm,convert-arith-to-llvm,convert-cf-to-llvm,reconcile-unrealized-casts)' \
  | mlir-runner -e main -entry-point-result=void -shared-libs=$LLVM_BUILD/lib/libmlir_runner_utils.so,$LLVM_BUILD/lib/libmlir_c_runner_utils.so
```

This reproducer is similar to upstream `convert-vector-to-gpu` loop tests with the `unsigned` keyword added to `scf.for`; no upstream or IREE pass was found that sets `unsigned` on an `scf.for` feeding `convert-vector-to-gpu`.

## Expected behaviour

`--convert-vector-to-gpu` preserves the `unsigned` (`unsignedCmp`) flag when rebuilding `scf.for`. With unsigned bounds `-1` (all ones) to `5`, the loop executes `0` iterations (`arith.cmpi ult`), and both pipelines print `0`.

## Actual behaviour

`--convert-vector-to-gpu` rebuilds `scf.for` without `unsigned`:
```mlir
    %0:2 = scf.for %arg1 = %c-1 to %c5 step %c1 iter_args(%arg2 = %arg0, %arg3 = %c0_i32) -> (vector<2x2xf16>, i32) {
```

When lowered to CF (`arith.cmpi slt`), signed `-1 < 5` executes `6` iterations instead of `0`. Both runs verify and exit with status 0, but produce different results:
- Reference pipeline (without `convert-vector-to-gpu`): prints `0`
- Pipeline with `convert-vector-to-gpu`: prints `6`

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `"replaceForOpWithNewSignature"`, `convert-vector-to-gpu unsigned`, `"convertForOpForMMA"`, `"unsignedCmp" scf.for` on 2026-12-29; no report of this bug found. Other `unsignedCmp` issues (#233223 closed, #241712 open, #252382 open) affect SCF canonicalization and dataflow analyses rather than `VectorToGPUCommon`.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`ConvertVectorToGPUPass` calls `convertVectorToMMAOps` (`VectorToGPU.cpp:612-614`), which calls `convertForOpForMMA` (`VectorToGPUUtils.cpp:121-140`), which rebuilds the loop in `replaceForOpWithNewSignature`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/VectorToGPUCommon/VectorToGPUUtils.cpp#L89-L118

The `scf::ForOp::create` call at lines 98–100 omits the trailing `bodyBuilder` and `unsignedCmp` arguments, so `unsignedCmp` defaults to `false`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/SCF/IR/SCFOps.td#L288-L293

Later, `convert-scf-to-cf` emits `arith.cmpi slt` instead of `arith.cmpi ult`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/SCFToControlFlow/SCFToControlFlow.cpp#L392-L396

**Possible fix direction (not tried):**

Pass `/*bodyBuilder=*/nullptr, loop.getUnsignedCmp()` to `scf::ForOp::create` in `replaceForOpWithNewSignature`.

</details>
