> **Draft note (delete before filing).** Draft, not filed. F410, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High because of condition 3: a production pass gives a wrong result that was shown by execution, on an unmodified upstream test function. `iree-compile` for WebGPU writes the same code; that was read in its IR and not run on a device.
> Against it: a comment in the source and one in the test say that the result is NaN for x < 0, and the test expects this code, so the maintainers may call it intended. The reason that the source comment gives ("matches C") does not hold for integral exponents. Only the GLSL path is affected; the OpenCL path writes `spirv.CL.pow`.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][spirv] The GLSL path of convert-math-to-spirv lowers math.powf with a non-constant exponent to exp(y * log(x)), which is NaN for pow(-2, 3) and pow(0, 0)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`powf.mlir`:
```mlir
module attributes {
  spirv.target_env = #spirv.target_env<#spirv.vce<v1.0, [Shader], []>, #spirv.resource_limits<>>
} {
func.func @powf_scalar(%lhs: f32, %rhs: f32) -> f32 {
  %0 = math.powf %lhs, %rhs : f32
  return %0: f32
}
func.func @main() {
  %minus_two = arith.constant -2.0 : f32
  %two = arith.constant 2.0 : f32
  %three = arith.constant 3.0 : f32
  %zero = arith.constant 0.0 : f32
  %0 = call @powf_scalar(%minus_two, %three) : (f32, f32) -> f32
  %1 = call @powf_scalar(%minus_two, %two) : (f32, f32) -> f32
  %2 = call @powf_scalar(%zero, %zero) : (f32, f32) -> f32
  vector.print %0 : f32
  vector.print %1 : f32
  vector.print %2 : f32
  return
}
}
```

Commands:
```console
$ mlir-opt powf.mlir --convert-math-to-spirv
$ LOWER="--convert-vector-to-llvm --convert-math-to-llvm --convert-arith-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts"
$ RUN="mlir-runner -e main -entry-point-result=void -shared-libs=$LLVM_BUILD/lib/libmlir_runner_utils.so,$LLVM_BUILD/lib/libmlir_c_runner_utils.so"
$ mlir-opt powf.mlir $LOWER | $RUN
$ mlir-opt powf.mlir --convert-math-to-spirv --convert-spirv-to-llvm $LOWER | $RUN
```

`@powf_scalar` is a function of `mlir/test/Conversion/MathToSPIRV/math-to-gl-spirv.mlir`, unmodified. `@main` calls it, and the last command converts the SPIR-V operations to LLVM to run them on the CPU.

## Expected behaviour

`-8`, `4` and `1`, as the second-to-last command prints them without the conversion to SPIR-V. With a constant exponent 3.0, `convert-math-to-spirv` handles the negative base, and pow(-2, 3) is -8. The lowering of `math.fpowi` looks at the parity of the exponent at run time.

## Actual behaviour

For this `Shader` target the pass writes:
```mlir
    %0 = spirv.GL.Log %arg0 : f32
    %1 = spirv.FMul %arg1, %0 : f32
    %2 = spirv.GL.Exp %1 : f32
```

The last command prints:
```
-nan
-nan
-nan
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `MathToSPIRV powf`, `math.powf spirv negative base`, `PowFOpPattern`, `spirv.GL.Pow powf NaN`, `convert-math-to-spirv powf exponent`, `math.powf dynamic exponent integer negative base` on 2026-12-28; no report of this bug found.
- PR #197727 introduced this lowering. From reading its diff, the code before it checked at run time whether the exponent is integral and odd.
- #132202 and #249225 report the same formula for `math.powf` in `math-expand-ops`, and #236563 for `math.fpowi`. PR #193231 (open) changes `math-expand-ops` and its tests, not this conversion.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The GLSL pattern looks at the parity only if the exponent is a constant with integral values. For a dynamic exponent it always writes `exp(y * log(x))`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/MathToSPIRV/MathToSPIRV.cpp#L500-L539

The comment says that this "yields NaN for x<0 (matches C)". For a finite negative base, C has a domain error only if the finite exponent is not an integer ([C11 draft](https://www.open-std.org/jtc1/sc22/wg14/www/docs/n1570.pdf), 7.12.7.4). For x = 0 and y = 0 the formula is 0 * -inf after the conversion to LLVM, which is NaN; without `convert-math-to-spirv` the program prints 1. The test comment repeats that the result is NaN for x < 0, so a fix has to change `@powf_scalar` and `@powf_vector`.

IREE keeps `math.powf` until this conversion for its WebGPU target. For a `linalg.generic` with a `math.powf` of two arguments, `iree-compile --iree-hal-target-backends=webgpu-spirv` (`d7527a5cff72`) writes the same three operations. `tosa.pow` of two arguments also gives them, with `--pass-pipeline="builtin.module(func.func(tosa-to-linalg),convert-math-to-spirv)"`. I put these two passes together by hand.

With a `Kernel` target the pass uses `spirv.CL.pow` instead.

**Possible fix direction (hypothesis, not compiled):**

For a dynamic exponent and finite, nonzero operands, compute the magnitude from `spirv.GL.FAbs` of the base, and test at run time, per element, whether the exponent is integral and odd: that gives the sign, and NaN for a negative base with a non-integral exponent. Return 1 for the exponent 0. A zero base, infinities and NaN need their own check.

</details>
