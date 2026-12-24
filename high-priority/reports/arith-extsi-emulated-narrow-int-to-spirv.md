> **Draft note (delete before filing).** F315, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 3: `convert-arith-to-spirv` gives silently wrong values, shown by execution, and `tosa-to-linalg` produces the input from an unmodified upstream test. Against it: only on targets without `Int8` (the default target environment has none); no real program was found; and with the default options of IREE the result is right, because the `i8` goes through memory and is sign-extended when it is loaded. IREE gives wrong values only with an option that is off by default.
> [F266](arith-index-cast-i1-to-spirv.md) is in the same file and is about `i1`; the cause differs. File them together or link them.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][spirv] convert-arith-to-spirv does not sign-extend narrow integers that are kept in i32 (arith.extsi i8 to i16 and arith.index_cast i8 to index turn negative values into positive ones)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`narrow.mlir`:
```mlir
func.func @indexCastOfSignExtend(%wide: i32) -> index {
  %arg0 = arith.trunci %wide : i32 to i8
  %ext = arith.extsi %arg0 : i8 to i16
  %idx = arith.index_cast %ext : i16 to index
  return %idx : index
}
```

`lossy.mlir`:
```mlir
func.func @indexCastOfIndexCast_lossy(%arg0: index) -> index {
  %0 = arith.index_cast %arg0 : index to i8
  %1 = arith.index_cast %0 : i8 to index
  return %1 : index
}
```

Commands:
```console
$ mlir-opt narrow.mlir --convert-arith-to-spirv
$ mlir-opt lossy.mlir --convert-arith-to-spirv
```

`lossy.mlir` is an unmodified test function of `mlir/test/Dialect/Arith/canonicalize.mlir`. Its comment there says that the truncation "must be preserved". `narrow.mlir` is `@indexCastOfSignExtend` of the same file; I only added the `arith.trunci`. I ran the commands on the commit above.

## Expected behaviour

Both functions return the low 8 bits of the argument, sign-extended: 200 gives -56.

## Actual behaviour

The default target environment has no `Int8` and no `Int16`, so both types are kept in `i32`. `narrow.mlir` becomes

```mlir
    %cst255_i32 = spirv.Constant 255 : i32
    %0 = spirv.BitwiseAnd %arg0, %cst255_i32 : i32
    %cst8_i32 = spirv.Constant 8 : i32
    %1 = spirv.ShiftLeftLogical %0, %cst8_i32 : i32, i32
    %2 = spirv.ShiftRightArithmetic %1, %cst8_i32 : i32, i32
```

The shift must be 24, so that the sign bit of the `i8` reaches the top. With 8 the result is never negative. `lossy.mlir` becomes a function that returns its argument:

```mlir
  func.func @indexCastOfIndexCast_lossy(%arg0: index) -> index {
    return %arg0 : index
  }
```

I also lowered both outputs to LLVM IR (`--convert-func-to-spirv --convert-spirv-to-llvm`) and ran them on x86. They return 128, 200 and 255 for these arguments. The same functions lowered with `--convert-arith-to-llvm`, or with `Int8` and `Int16` in the target environment, return -128, -56 and -1.

`tosa-to-linalg` creates this `arith.extsi` from two `tosa.cast` ops. `cast.mlir` is an unmodified function of `mlir/test/Dialect/Tosa/canonicalize.mlir`:
```mlir
func.func @test_canonicalize_narrowing_cast_i32_to_i8_to_i16(%arg0: tensor<13x21x3xi32>) -> tensor<13x21x3xi16> {
  %0 = tosa.cast %arg0 : (tensor<13x21x3xi32>) -> tensor<13x21x3xi8>
  %1 = tosa.cast %0 : (tensor<13x21x3xi8>) -> tensor<13x21x3xi16>
  return %1 : tensor<13x21x3xi16>
}
```

```console
$ mlir-opt cast.mlir --pass-pipeline='builtin.module(func.func(tosa-to-linalg,linalg-fuse-elementwise-ops,convert-arith-to-spirv))'
```

The body of the `linalg.generic` then has the same shift by 8. IREE (`d7527a5cff72`) uses these patterns. For `--iree-vulkan-target=videocore_vii` and with `--iree-dispatch-creation-enable-early-trunc-fusion`, its program returns 200 for 200 and 255 for -1 on a software Vulkan device. Without that option, which is off by default, the shift is also 8, but the value is stored and loaded in between, which extends the sign, and the results are right.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ExtSIPattern`, `convert-arith-to-spirv extsi`, `ArithToSPIRV index_cast i8`, `ArithToSPIRV emulated i8 sign` on 2026-12-23; no report of this bug found.
- PR #186136 (merged) fixed the same problem for `arith.sitofp` and `arith.uitofp` in this file. Its description says that the upper bits of the widened value "may contain garbage". It did not change `arith.extsi` and `arith.index_cast`.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

There are three places. In `ExtSIPattern`, when both types are kept in `i32`, the shift is the difference of the two original widths. It must be the width of the storage type minus the width of the source. For a result of `i32` both are the same, and the upstream tests only have that case:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/ArithToSPIRV/ArithToSPIRV.cpp#L986-L1009

When only the source is kept in `i32`, for example with `Int16` but without `Int8`, the pattern uses `spirv.SConvert` on the whole `i32`. For `narrow.mlir` with such a target environment the result is wrong too:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/ArithToSPIRV/ArithToSPIRV.cpp#L1010-L1013

`arith.index_cast` goes through `TypeCastingOpPattern`, which forwards the operand if the converted types are equal. So `index` to `i8` does not truncate, and `i8` to `index` does not extend:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/ArithToSPIRV/ArithToSPIRV.cpp#L1171-L1174

`--canonicalize` can bring a program to this pattern: it folds `index_cast(extsi(x))` to `index_cast(x)`.

**Possible fix direction:**

Sign-extend the source inside its storage type first, as `IntToFPPattern` does since PR #186136, and then convert. As a local experiment I did this for `arith.extsi` and `arith.index_cast`, and masked the source for `arith.index_castui`. All results above are then right, also with `--canonicalize` first, and the tests in `Dialect/{Affine,Arith,Func,GPU,Linalg,MemRef,SCF,SparseTensor,SPIRV,Tensor,Tosa,Vector,XeGPU}`, `Conversion` and `Transforms` give the same results as before.

</details>
