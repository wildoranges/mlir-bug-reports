> **Do not file: reported by someone else on 2026-12-28 as [#256991](https://github.com/llvm/llvm-project/issues/256991).** What this draft has more: `iree-compile` gives the wrong value too, and the value was shown by execution.
> **Draft note (delete before filing).** F413, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority conditions 1 and 3: `iree-compile` and `--tosa-to-linalg-pipeline` silently give a wrong value for a valid function, and the wrong value was shown by execution. Against it: only a constant that is `true` everywhere is affected, and no producer of a direct cast from `i1` to a floating-point type was found; torch-mlir converts to `i8` first, and that folds to 1.0.
> The sibling branch of the same function had the same bug (#57951) and was fixed by PR #147078.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][tosa] CastOp::fold turns a constant true into -1.0 when tosa.cast converts i1 to a floating-point type (silent wrong value)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux
- IREE runs: `d7527a5cff72` (assertions on)

## Reproducer

`fold.mlir` is `@test_fold_i1_to_i32_cast` of `mlir/test/Dialect/Tosa/canonicalize.mlir`; only the result type is changed, from `i32` to `f32`, and the name of the function:
```mlir
func.func @test_fold_i1_to_f32_cast() -> tensor<f32> {
  %0 = "tosa.const"() <{values = dense<1> : tensor<i1>}> : () -> tensor<i1>
  %1 = "tosa.cast"(%0) <{input_unsigned = false}> : (tensor<i1>) -> tensor<f32>
  return %1 : tensor<f32>
}
```

```console
$ mlir-opt fold.mlir --canonicalize
```

`exec.mlir` prints the converted values:
```mlir
func.func private @printMemrefF32(tensor<*xf32>)

func.func private @mask_to_float(%mask: tensor<4xi1>) -> tensor<4xf32> {
  %0 = tosa.cast %mask : (tensor<4xi1>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

func.func @main() {
  %mask = "tosa.const"() <{values = dense<true> : tensor<4xi1>}> : () -> tensor<4xi1>
  %0 = call @mask_to_float(%mask) : (tensor<4xi1>) -> tensor<4xf32>
  %1 = tensor.cast %0 : tensor<4xf32> to tensor<*xf32>
  call @printMemrefF32(%1) : (tensor<*xf32>) -> ()
  return
}
```

```console
$ mlir-opt exec.mlir --pass-pipeline='builtin.module(inline,func.func(tosa-to-linalg),func.func(tosa-to-arith),one-shot-bufferize{bufferize-function-boundaries},func.func(convert-linalg-to-loops),convert-scf-to-cf,expand-strided-metadata,finalize-memref-to-llvm,convert-arith-to-llvm,convert-func-to-llvm,convert-cf-to-llvm,reconcile-unrealized-casts)' | mlir-runner -e main --entry-point-result=void -shared-libs=$LLVM_BUILD/lib/libmlir_runner_utils.so,$LLVM_BUILD/lib/libmlir_c_runner_utils.so
```

## Expected behaviour

`true` becomes 1.0, and `exec.mlir` prints `[1,  1,  1,  1]`. It does so when `inline` is left out of the pipeline, because the cast is then not folded and `tosa-to-linalg` lowers it to `arith.uitofp`. The folder also gives 1 for `i1` to `i32`, and 1.0 for the same constant when it is cast to `i8` first and then to `f32`. `tosa-downgrade-1-1-to-1-0` rewrites a cast from `i1` to `f32` that is not constant in this way.

The cast from bool to fp32 is listed for TOSA `1.1.draft` (`TosaComplianceData.h.inc`), and `fold.mlir` passes `--tosa-attach-target="specification_version=1.1.draft profiles=pro_int,pro_fp" --tosa-validate=strict-op-spec-alignment`. With `--canonicalize` after that, the result is still -1.0. Strict validation for TOSA 1.0 rejects the cast. `--tosa-to-linalg-pipeline` folds the constant before it attaches its 1.0 target. For a signless `i1` input, the verifier rejects `input_unsigned(true)`.

## Actual behaviour

```mlir
module {
  func.func @test_fold_i1_to_f32_cast() -> tensor<f32> {
    %0 = tosa.const  values(dense<-1.000000e+00> : tensor<f32>) : () -> tensor<f32>
    return %0 : tensor<f32>
  }
}
```

`exec.mlir` prints `[-1,  -1,  -1,  -1]`. There is no diagnostic.

`--tosa-to-linalg-pipeline` and `tosa-to-linalg` alone write the same constant. With IREE, a complete compilation of `fold.mlir` gives a program that returns -1:

```console
$ iree-compile fold.mlir --iree-input-type=tosa --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=generic -o fold.vmfb
$ iree-run-module --device=local-sync --module=fold.vmfb --function=test_fold_i1_to_f32_cast
EXEC @test_fold_i1_to_f32_cast
result[0]: hal.buffer_view
f32=-1
```

The constant does not have to be in the source. `mlir-opt --canonicalize` turns this function into a constant of -1.0, too, because the comparison folds to `true` first:

```mlir
func.func @f(%arg0: tensor<4xi32>) -> tensor<4xf32> {
  %0 = tosa.equal %arg0, %arg0 : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
  %1 = tosa.cast %0 : (tensor<4xi1>) -> tensor<4xf32>
  return %1 : tensor<4xf32>
}
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `tosa.cast fold i1`, `tosa cast bool constant fold -1`, `tosa CastOp::fold`, `tosa.cast boolean float canonicalize`, `tosa.cast i1 f32 wrong value`, `tosa CastOp fold input_unsigned` and `tosa.cast bool f32 -1.0` on 2026-12-28; no report of this bug found.
- #57951 and #148846 are the same mistake for the cast from bool to a wider integer. PR #147078 fixed it in the integer branch only.
- #150302 (PR #150370) and PR #232254 fixed the folds in the other direction, from integers and floating-point values to bool.
- #248986 is about `tosa-downgrade-1-1-to-1-0` and the cast from f32 to bool. It is not a fold.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The branch from integer to floating point reads the value as unsigned only if the type is explicitly unsigned or `input_unsigned` is set. `i1` is signless, so the one-bit value 1 is read as a signed integer, which is -1:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Tosa/IR/TosaCanonicalizations.cpp#L2059-L2066

The branch from integer to integer in the same function has the check for `i1`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Tosa/IR/TosaCanonicalizations.cpp#L2090-L2099

`tosa-to-linalg` treats `i1` as a boolean, too:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp#L606-L609

**Possible fix direction (hypothesis, not compiled):**

Add `inETy.isInteger(1)` to the condition of `unsign`.

</details>
