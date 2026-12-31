> **Draft note (delete before filing).** Draft, not filed. F072, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High because of condition 3: the wrong results were shown by execution with upstream MLIR. IREE's own conversion of StableHLO writes the op, and its CPU pipeline expands it with this pattern.
> Against it: the StableHLO program is hand-written and no real program was found that rounds an FNUZ value. IREE's compile fails after the expansion because nothing lowers `math.round` on 8-bit floats, and it fails in the same way for `f8E5M2`, which has a standard bias. Do not present IREE as miscompiling.
> F072 was on the lower list before. Its old title also names unsigned float types; that part is not in this report, because `f8E8M0FNU` can represent neither 2.5 nor 0.

# [fuzzer-found][mlir][math] The expansion of math.roundeven in math-expand-ops assumes an IEEE-like exponent bias and rounds 2.5 to 3 for FNUZ 8-bit floats and f80

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`roundeven.mlir`:
```mlir
func.func @roundeven(%arg: f8E5M2FNUZ) -> f8E5M2FNUZ {
  %res = math.roundeven %arg : f8E5M2FNUZ
  return %res : f8E5M2FNUZ
}
func.func @main() {
  %a = arith.constant 0.5 : f8E5M2FNUZ
  %b = arith.constant 1.5 : f8E5M2FNUZ
  %c = arith.constant 2.5 : f8E5M2FNUZ
  %d = arith.constant 3.5 : f8E5M2FNUZ
  %e = arith.constant -0.5 : f8E5M2FNUZ
  %f = arith.constant -2.5 : f8E5M2FNUZ
  %ra = call @roundeven(%a) : (f8E5M2FNUZ) -> f8E5M2FNUZ
  %rb = call @roundeven(%b) : (f8E5M2FNUZ) -> f8E5M2FNUZ
  %rc = call @roundeven(%c) : (f8E5M2FNUZ) -> f8E5M2FNUZ
  %rd = call @roundeven(%d) : (f8E5M2FNUZ) -> f8E5M2FNUZ
  %re = call @roundeven(%e) : (f8E5M2FNUZ) -> f8E5M2FNUZ
  %rf = call @roundeven(%f) : (f8E5M2FNUZ) -> f8E5M2FNUZ
  vector.print %ra : f8E5M2FNUZ
  vector.print %rb : f8E5M2FNUZ
  vector.print %rc : f8E5M2FNUZ
  vector.print %rd : f8E5M2FNUZ
  vector.print %re : f8E5M2FNUZ
  vector.print %rf : f8E5M2FNUZ
  return
}
```

Command:
```console
$ mlir-opt roundeven.mlir --math-expand-ops --math-extend-to-supported-types=target-type=f32 --convert-arith-to-apfloat --convert-vector-to-scf --convert-scf-to-cf --convert-to-llvm --reconcile-unrealized-casts | mlir-runner -e main -entry-point-result=void -shared-libs=$LLVM_BUILD/lib/libmlir_runner_utils.so,$LLVM_BUILD/lib/libmlir_c_runner_utils.so,$LLVM_BUILD/lib/libmlir_apfloat_wrappers.so
```

The passes after `--math-expand-ops` only make the 8-bit arithmetic executable. The function `@roundeven` is `@roundeven32` of `mlir/test/Dialect/Math/expand-math.mlir` with another type and name. I ran the commands shown here and below on the commit above.

## Expected behaviour

Halfway cases are rounded to even. Without `--math-expand-ops` the program does that.

| value | 0.5 | 1.5 | 2.5 | 3.5 | -0.5 | -2.5 |
|---|---|---|---|---|---|---|
| without `--math-expand-ops` | 0 | 2 | 2 | 4 | 0 | -2 |
| with `--math-expand-ops` | **1** | 2 | **3** | 4 | **-1** | **-3** |

## Actual behaviour

The second row of the table. The expansion subtracts 15 from the exponent field; the bias of `f8E5M2FNUZ` is 16:

```console
$ mlir-opt roundeven.mlir --math-expand-ops
# (excerpt of @roundeven)
    %c15_i8 = arith.constant 15 : i8
    %1 = math.round %arg0 : f8E5M2FNUZ
    %5 = arith.subi %4, %c15_i8 : i8
    %8 = arith.subi %7, %c15_i8 : i8
```

I ran all 256 values of some 8-bit types with and without the pass:

| type | bias | bias used | different results | for the values |
|---|---|---|---|---|
| `f8E5M2FNUZ` | 16 | 15 | 4 | ±0.5, ±2.5 |
| `f8E4M3FNUZ` | 8 | 7 | 8 | ±0.5, ±2.5, ±4.5, ±6.5 |
| `f8E4M3B11FNUZ` | 11 | 7 | 8 | ±0.5, ±2.5, ±4.5, ±6.5 |
| `f8E5M2`, `f8E4M3`, `f8E4M3FN`, `f8E3M4` | as used | | 0 | |

Downstream, IREE (`d7527a5cff72`) uses this pattern when it compiles for x86-64 without SSE4.1. It converts `stablehlo.round_nearest_even` on `tensor<8xf8E5M2FNUZ>` to such a `math.roundeven`, and the expansion subtracts 15 there too. I saw this in the IR dumps of a hand-written program. The compile then fails for another reason, also for `f8E5M2` (`math.round` on 8-bit floats is not lowered), so this is not a wrong result from IREE.

`f80` is wrong too. On x86-64, 0.5, 2.5, 4.5 and -2.5 give 1, 3, 5 and -3.

<details>
<summary>The program for f80</summary>

```mlir
func.func @roundeven(%arg: f80) -> f80 {
  %res = math.roundeven %arg : f80
  return %res : f80
}
func.func @print_roundeven(%a: f64) {
  %x = arith.extf %a : f64 to f80
  %y = call @roundeven(%x) : (f80) -> f80
  %z = arith.truncf %y : f80 to f64
  vector.print %z : f64
  return
}
func.func @main() {
  %a = arith.constant 0.5 : f64
  %b = arith.constant 1.5 : f64
  %c = arith.constant 2.5 : f64
  %d = arith.constant 3.5 : f64
  %e = arith.constant 4.5 : f64
  %f = arith.constant -2.5 : f64
  call @print_roundeven(%a) : (f64) -> ()
  call @print_roundeven(%b) : (f64) -> ()
  call @print_roundeven(%c) : (f64) -> ()
  call @print_roundeven(%d) : (f64) -> ()
  call @print_roundeven(%e) : (f64) -> ()
  call @print_roundeven(%f) : (f64) -> ()
  return
}
```

`mlir-opt f80.mlir --math-expand-ops --convert-vector-to-scf --convert-scf-to-cf --convert-vector-to-llvm --convert-to-llvm --reconcile-unrealized-casts | mlir-runner -e main -entry-point-result=void -shared-libs=$LLVM_BUILD/lib/libmlir_runner_utils.so,$LLVM_BUILD/lib/libmlir_c_runner_utils.so` prints 1, 2, 3, 4, 5, -3; without `--math-expand-ops` it prints 0, 2, 2, 4, 4, -2.

</details>

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `convertRoundEvenOp`, `math.roundeven f8`, `math-expand-ops roundeven`, `math.roundeven`, `math.roundeven miscompile`, `math-expand-ops round f8E4M3B11FNUZ` on 2026-12-25; no report of this bug found.
- Same class: in the review of PR #170028, the expansion of `math.ceil` was changed to take the bias from `fltSemantics`, [because of the FNUZ types](https://github.com/llvm/llvm-project/pull/170028#discussion_r2770831717). The expansion of `math.roundeven` was not changed.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The bias is computed from the number of exponent bits:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Math/Transforms/ExpandOps.cpp#L694-L717

It is subtracted from the exponent of the operand and of the rounded value:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Math/Transforms/ExpandOps.cpp#L723-L729

For 2.5 in `f8E5M2FNUZ` (`0 10001 01`) the exponent is 17 - 16 = 1, but the expansion gets 17 - 15 = 2. That is not less than the 2 bits of the mantissa, so 2.5 does not count as a halfway case and the result of `math.round` stays. For 0.5 the expansion gets 0 instead of -1 and misses the special case for ±0.5.

For `f80` the explicit integer bit is counted as an exponent bit, so `exponentWidth` is 16 instead of 15 and the bias is 32767 instead of 16383.

**Possible fix direction (hypothesis):**

Compute the bias from `fltSemantics`, as `convertCeilOp` does:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Math/Transforms/ExpandOps.cpp#L292-L296

`f80` also needs another shift for the exponent, or a match failure.

</details>
