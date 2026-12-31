> Draft, not filed. I do not plan to file it unless someone asks. F368.
> Lower because no real program was found that brings an `f80` or `f128` `math.ceil` to this pass (`tosa-to-linalg` writes one from a hand-written `tosa.ceil` on `f80`, a type that TOSA does not have), and no pipeline was found that uses the expansion of `math.ceil`: IREE and torch-mlir use the patterns of this pass, but select other operations by name.

# [fuzzer-found][mlir][math] math-expand-ops returns the operand of math.ceil unchanged for f80, and for some f128 values

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`ceil.mlir`:
```mlir
func.func @ceil(%a: f80) -> f80 {
  %ret = math.ceil %a : f80
  return %ret : f80
}
func.func @print_ceil(%a: f64) {
  %x = arith.extf %a : f64 to f80
  %y = call @ceil(%x) : (f80) -> f80
  %z = arith.truncf %y : f80 to f64
  vector.print %z : f64
  return
}
func.func @main() {
  %a = arith.constant 1.5 : f64
  %b = arith.constant 2.0 : f64
  %c = arith.constant 1.0e10 : f64
  %d = arith.constant 0.5 : f64
  %e = arith.constant -7.25 : f64
  call @print_ceil(%a) : (f64) -> ()
  call @print_ceil(%b) : (f64) -> ()
  call @print_ceil(%c) : (f64) -> ()
  call @print_ceil(%d) : (f64) -> ()
  call @print_ceil(%e) : (f64) -> ()
  return
}
```

Command:
```console
$ mlir-opt ceil.mlir --math-expand-ops --convert-vector-to-scf --convert-scf-to-cf --convert-vector-to-llvm --convert-to-llvm --reconcile-unrealized-casts | mlir-runner -e main -entry-point-result=void -shared-libs=$LLVM_BUILD/lib/libmlir_runner_utils.so,$LLVM_BUILD/lib/libmlir_c_runner_utils.so
```

`f128.mlir`:
```mlir
func.func @ceil(%a: f128) -> f128 {
  %ret = math.ceil %a : f128
  return %ret : f128
}
func.func @main() -> (f128, f128, f128) {
  %n = arith.constant 21.0 : f128
  %m = arith.constant 10.0 : f128
  %a = arith.divf %n, %m : f128
  %b = arith.constant 1.5 : f128
  %c = arith.constant 18446744073709551616.0 : f128
  %0 = call @ceil(%a) : (f128) -> f128
  %1 = call @ceil(%b) : (f128) -> f128
  %2 = call @ceil(%c) : (f128) -> f128
  return %0, %1, %2 : f128, f128, f128
}
```

```console
$ mlir-opt f128.mlir --math-expand-ops --inline --canonicalize
```

The function `@ceil` is `@ceilf_func` of `mlir/test/Dialect/Math/expand-math.mlir` with another type and name. I ran the commands on the commit above.

## Expected behaviour

The first program prints `2 2 1e+10 1 -7` (one value per line), as it does without `--math-expand-ops`. In the second one, the values are 3, 2 and 2^64; without `--math-expand-ops` they fold to that.

## Actual behaviour

The first program prints its operands:

```
1.5
2
1e+10
0.5
-7.25
```

The threshold in the expansion is 0, so the check for large values is always true:

```mlir
    %c0_i80 = arith.constant 0 : i80
    %c32767_i80 = arith.constant 32767 : i80
    %1 = arith.andi %0, %c32767_i80 : i80
    %2 = arith.cmpi uge, %1, %c0_i80 : i80
    %9 = arith.select %2, %arg0, %8 : f80
```

For `f128`, `ceil(2.1)` folds to `2.100000e+00`, and `ceil(1.5)` to 2, which is right. 2^64 is not recognized as large and goes through `arith.fptosi %cst : f128 to i64`, where it does not fit.

As a control I changed `@ceil` to take and return `f64` and called it on `%a` directly, without the two casts. That program prints the right values.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `convertCeilOp`, `math.ceil f80`, `math-expand-ops ceil`, `math-expand-ops f80`, `math-expand-ops f128`, `math.ceil expansion f64 wrong`, `math.ceil miscompile` on 2026-12-25; no report of this bug found.
- The check was added by PR #170028. From reading its diff, the expansion had no such check before.
- #218111 (the sign of zero) and #243065 (`f8E8M0FNU`) are other bugs in the same expansion.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The mask and the threshold are computed in 64 bits:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Math/Transforms/ExpandOps.cpp#L312-L321

- `(1ull << (bitWidth - 1)) - 1` shifts by 79 for `f80` and by 127 for `f128`, which is undefined behaviour in C++. In this build the results are 2^15 - 1 and 2^63 - 1.
- `uint64_t(bias + mantissaWidth) << mantissaWidth` is 16446 << 63 for `f80`, which leaves 0 in 64 bits. For `f128`, the 64-bit value 16495 is shifted by 112, which is undefined too. This build emitted `0x406F000000000000`, with the exponent in the low half of the value.

The low 63 bits of 2.1 in `f128` are `0x4CCCCCCCCCCCCCCD`, not less than that threshold, so 2.1 counts as a large value.

**Possible fix direction (hypothesis):**

Compute both constants as `APInt` of the width of the type. That is not enough by itself:

- `f80` has an explicit integer bit, so its exponent starts at bit 64 and not at bit `mantissaWidth` = 63.
- For `f128`, values from 2^63 to 2^112 do not fit into the `i64` that `createTruncatedFPValue` converts to.

A match failure for these two types would be a simpler fix.

</details>
