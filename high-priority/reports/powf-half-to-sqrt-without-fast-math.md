> **Draft note (delete before filing).** Draft, not filed. F407, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High because of conditions 1 and 3: `iree-compile` gives a wrong result for a valid program, and two production passes give wrong results that were shown by execution.
> Against it: the report is only about the bases -inf and -0.0, the upstream tests of both passes expect the rewrite without fast-math flags, and the programs are hand-written. For the exponent 0.5 and the base -0.0 it is only the sign of a zero; the other three cases are NaN for inf or 0, and -inf for inf.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][math] math.powf with the constant exponent 0.5 or -0.5 is rewritten to a square root without fast-math flags (wrong result for -inf and -0.0)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux
- IREE run: `d7527a5cff72` (assertions on); its bundled llvm-project has the same rewrite in `ExpandOps.cpp`

## Reproducer

`pow.mlir`:
```mlir
func.func @powers(%x: f32) {
  %half = arith.constant 0.5 : f32
  %minus_half = arith.constant -0.5 : f32
  %0 = math.powf %x, %half : f32
  %1 = math.powf %x, %minus_half : f32
  vector.print %0 : f32
  vector.print %1 : f32
  return
}
func.func @main() {
  %minus_inf = arith.constant 0xFF800000 : f32
  %minus_zero = arith.constant -0.0 : f32
  call @powers(%minus_inf) : (f32) -> ()
  call @powers(%minus_zero) : (f32) -> ()
  return
}
```

Commands:
```console
$ LOWER="--convert-vector-to-llvm --convert-math-to-llvm --convert-arith-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts"
$ RUN="mlir-runner -e main -entry-point-result=void -shared-libs=$LLVM_BUILD/lib/libmlir_runner_utils.so,$LLVM_BUILD/lib/libmlir_c_runner_utils.so"
$ mlir-opt pow.mlir $LOWER | $RUN
$ mlir-opt pow.mlir --convert-math-to-xevm=convert-to-ocl=false $LOWER | $RUN
$ mlir-opt pow.mlir --math-expand-ops $LOWER | $RUN
```

`convert-to-ocl=false` keeps the `math.sqrt` that the pass writes, so that the program runs on the CPU. With the default options the pass goes on to a call of `__spirv_ocl_sqrt`.

## Expected behaviour

The first command prints `inf`, `0`, `0`, `inf`: pow(-inf, 0.5), pow(-inf, -0.5), pow(-0.0, 0.5) and pow(-0.0, -0.5). The f32 folder of `math.powf` calls `powf` and gives the same values, and the direct lowering uses `llvm.pow`. They are also the values of [Annex F.10.4.4 of the C11 draft](https://www.open-std.org/jtc1/sc22/wg14/www/docs/n1570.pdf). I expect the two passes to keep these results, because the operations have no fast-math flags.

## Actual behaviour

The second and the third command both print:

```
-nan
-nan
-0
-inf
```

The passes replace the operations by `math.sqrt` and `math.rsqrt`, and `math-expand-ops` expands the latter further. The square root of -inf is NaN, and the square root of -0.0 is -0.0.

It also happens in a whole compile with IREE, which uses the pattern of `math-expand-ops`. `iree-pow.mlir`:
```mlir
func.func @pow(%x: tensor<4xf32>) -> tensor<4xf32> {
  %half = arith.constant 0.5 : f32
  %e = tensor.empty() : tensor<4xf32>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%x : tensor<4xf32>) outs(%e : tensor<4xf32>) {
  ^bb0(%a: f32, %out: f32):
    %1 = math.powf %a, %half : f32
    linalg.yield %1 : f32
  } -> tensor<4xf32>
  return %0 : tensor<4xf32>
}
```
```console
$ iree-compile --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=generic iree-pow.mlir -o pow.vmfb
$ iree-run-module --module=pow.vmfb --function=pow --input="4xf32=-inf -0.0 4 inf"
EXEC @pow
result[0]: hal.buffer_view
4xf32=-NAN -0 2 INF
```

A program with the same function gives `INF 0 2 INF` with the `vmvx` backend.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `PowFStrengthReduction`, `math.powf sqrt -0.0`, `"powf" "algebraic simplification"`, `math.powf rsqrt fastmath`, `"pow(x, 0.5)"`, `math-expand-ops powf`, `convertPowfOp sqrt` on 2026-12-28; no report of this bug found.
- PR #205592 fixed the same rewrite in the AMDGPU backend: it now needs `nsz` and `ninf`. Its description says that `afn` alone is not sufficient.
- #249225 is about `math.powf` with a dynamic exponent in `math-expand-ops`. It lists the constants 0.5 and -0.5 as special cases that the pass handles, and does not say that their results are wrong.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`PowFStrengthReduction` checks only the exponent. It copies the fast-math flags to the new operations, but does not look at them:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Math/Transforms/AlgebraicSimplification.cpp#L103-L121

The rewrite for the exponent 0.75 there has the same problem for the base -inf. `convertPowfOp` in `math-expand-ops` has its own copy of the two rewrites:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Math/Transforms/ExpandOps.cpp#L438-L449

The tests of both expect the rewrite on operations without flags (`@pow_sqrt`, `@pow_rsqrt` and `@pow_0_75` in `algebraic-simplification.mlir`, `@powf_func_half` and `@powf_func_neghalf` in `expand-math.mlir`), so a fix has to change them. `@powf_strength_reduction` in `mlir/test/Conversion/MathToXeVM/algebraic-simplification.mlir` expects it with `afn` alone. None of these tests evaluates the result for -inf or -0.0.

`LibCallSimplifier::replacePowWithSqrt` in LLVM does the same rewrite. Without `nsz` it adds a `fabs`, and without `ninf` it adds a `select` for -inf. For the exponent -0.5 it also needs `afn` or `reassoc`, because the reciprocal can add a rounding step. That is visible here, too: for the base 6, the last bit of the result changes (0x3ED105EC to 0x3ED105EB). This report is about the special values, not about that bit.

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/llvm/lib/Transforms/Utils/SimplifyLibCalls.cpp#L2473-L2530

`tosa.pow` with a constant exponent of 0.5 also ends as `math.sqrt` with `--pass-pipeline="builtin.module(func.func(tosa-to-linalg),linalg-fuse-elementwise-ops,canonicalize,math-expand-ops)"`. I put these passes together by hand.

Flang uses the patterns of `AlgebraicSimplification.cpp`, too, in `flang-algebraic-simplification`. I only read that code, at `a3d2ef164f1e` (2026-12-12). Fortran does not allow a negative value to a real power, so only the base -0.0 matters there.

**Possible fix direction (hypothesis, not compiled):**

Add the `fabs` and the `select` as LLVM does, before the reciprocal is taken, and decide whether the extra rounding for -0.5 is acceptable without `afn` or `reassoc`. Or leave `math.powf` as it is when the flags do not allow the rewrite. In `convertPowfOp` this has to return a failure before the general `exp(b * log(a))`, which gives NaN for -inf as well.

</details>
