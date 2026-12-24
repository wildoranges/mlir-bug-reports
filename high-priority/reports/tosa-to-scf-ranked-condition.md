> **Draft note (delete before filing).** F168, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High: `iree-compile` fails on valid TOSA programs that `--tosa-validate` accepts, and on its own end-to-end test when the condition is written as `tensor<1xi1>`. F168 was on the public lower-priority list; `tosa.while_loop` is new.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][tosa] tosa-to-scf reads the condition of tosa.cond_if and tosa.while_loop with a tensor.extract without indices (invalid IR for tensor<1xi1>; iree-compile fails on valid programs)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux
- IREE runs: `d7527a5cff72` (assertions on), whose bundled llvm-project (`d894eac409`) has the same code as the commit above

## Reproducer

`cond.mlir`:
```mlir
func.func @max(%a: tensor<1xi32>, %b: tensor<1xi32>) -> tensor<1xi32> {
  %c = tosa.greater %a, %b : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi1>
  %0 = tosa.cond_if %c (%x = %a, %y = %b) : tensor<1xi1> (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi32> {
  ^bb0(%x: tensor<1xi32>, %y: tensor<1xi32>):
    tosa.yield %x : tensor<1xi32>
  } else {
  ^bb0(%x: tensor<1xi32>, %y: tensor<1xi32>):
    tosa.yield %y : tensor<1xi32>
  }
  return %0 : tensor<1xi32>
}
```

`while.mlir`:
```mlir
func.func @countdown(%n: tensor<1xi32>) -> tensor<1xi32> {
  %0 = tosa.while_loop (%i = %n) : (tensor<1xi32>) -> tensor<1xi32> {
    %zero = "tosa.const"() <{values = dense<0> : tensor<1xi32>}> : () -> tensor<1xi32>
    %c = tosa.greater %i, %zero : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi1>
    tosa.yield %c : tensor<1xi1>
  } do {
  ^bb0(%i: tensor<1xi32>):
    %minus_one = "tosa.const"() <{values = dense<-1> : tensor<1xi32>}> : () -> tensor<1xi32>
    %next = tosa.add %i, %minus_one : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi32>
    tosa.yield %next : tensor<1xi32>
  }
  return %0 : tensor<1xi32>
}
```

Commands:
```console
$ mlir-opt cond.mlir --tosa-to-scf
$ mlir-opt while.mlir --tosa-to-scf
$ iree-compile --output-format=vm-bytecode --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=generic cond.mlir -o out.vmfb
$ iree-compile --output-format=vm-bytecode --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=generic while.mlir -o out.vmfb
```

The inputs are valid: the verifiers ask for a condition with one element, and its rank does not matter (for `tosa.cond_if` since PR #149791). `--tosa-validate` accepts both programs (after `--tosa-attach-target` with `profiles=pro_int extensions=controlflow`). `@test_cond_if_i64_yield_with_call` in `mlir/test/Dialect/Tosa/tosa-narrow-i64-to-i32.mlir` has such a condition and fails in the same way.

I ran the commands shown here and below on the commit above.

## Expected behaviour

`--tosa-to-scf` should produce valid IR, as it does for `tensor<i1>`.

## Actual behaviour

```console
$ mlir-opt cond.mlir --tosa-to-scf
cond.mlir:3:8: error: 'tensor.extract' op incorrect number of indices for extract_element
  %0 = tosa.cond_if %c (%x = %a, %y = %b) : tensor<1xi1> (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi32> {
       ^
cond.mlir:3:8: note: see current operation: %1 = "tensor.extract"(%0) : (tensor<1xi1>) -> i1
$ mlir-opt while.mlir --tosa-to-scf
while.mlir:5:5: error: 'tensor.extract' op incorrect number of indices for extract_element
    tosa.yield %c : tensor<1xi1>
    ^
while.mlir:5:5: note: see current operation: %5 = "tensor.extract"(%4) : (tensor<1xi1>) -> i1
```

`iree-compile` stops with the same errors, because `tosa-to-scf` runs early in its TOSA input pipeline. When the tensors have rank 0 instead of 1, both programs compile and return the right values (5 for the maximum of 3 and 5, 0 for the countdown from 3). IREE's end-to-end test `tests/e2e/tosa_ops/if.mlir` compiles as it is, and fails in the same way when its conditions are written as `tensor<1xi1>`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `tosa.cond_if`, `IfOpConverter`, `tosa-to-scf tensor.extract` on 2026-12-22; no report of this bug found.
- PR #255205 (open, 2026-12-22, for #255130) rewrites the lowering of `tosa.while_loop` in the same file. It still reads the condition with a `tensor.extract` without indices, so it does not change this bug.
- PR #149791 (2025-07) allowed conditions of any rank with one element. It did not change this conversion.
- Same file, another bug: #255130 (types of `tosa.while_loop`).

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`IfOpConverter` and `inlineWhileCase` create the `tensor.extract` without indices, which is only valid for rank 0:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/TosaToSCF/TosaToSCF.cpp#L62-L71

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/TosaToSCF/TosaToSCF.cpp#L49-L52

**Possible fix direction (hypothesis):**

Pass one zero index per dimension of the condition.

</details>
