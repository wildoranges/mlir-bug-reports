# [fuzzer-found][mlir][tosa] ClampIsNoOp stores unsigned bounds in signed int64_t, silently deleting ui64 clamps and asserting on >64-bit integers

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

### 1. Silent miscompilation on `ui64`

`clamp-ui64-miscompile.mlir`:
```mlir
func.func @clamp_ui64(%arg0: tensor<4xui64>) -> tensor<4xui64> {
  %0 = tosa.clamp %arg0 min_val(0 : ui64) max_val(10 : ui64) : (tensor<4xui64>) -> tensor<4xui64>
  return %0 : tensor<4xui64>
}
```

Commands:
```console
$ mlir-opt clamp-ui64-miscompile.mlir --pass-pipeline='builtin.module(func.func(canonicalize))'
$ mlir-opt clamp-ui64-miscompile.mlir --tosa-to-linalg-pipeline
```

The same silent deletion also happens for `min_val(9223372036854775808 : ui64) max_val(18446744073709551615 : ui64)` (where `min_val = 2^63` wraps to `INT64_MIN <= 0` and `max_val = 2^64 - 1` wraps to `-1 >= -1`).

Executable reproducer (`clamp-ui64-exec.mlir`):
```mlir
func.func private @printMemrefI64(tensor<*xi64>)

func.func @clamp_ui64(%arg0: tensor<4xi64>) -> tensor<4xi64> {
  %u = builtin.unrealized_conversion_cast %arg0 : tensor<4xi64> to tensor<4xui64>
  %0 = tosa.clamp %u min_val(0 : ui64) max_val(10 : ui64) : (tensor<4xui64>) -> tensor<4xui64>
  %s = builtin.unrealized_conversion_cast %0 : tensor<4xui64> to tensor<4xi64>
  return %s : tensor<4xi64>
}

func.func @main() {
  %c = arith.constant dense<[0, 5, 10, 100]> : tensor<4xi64>
  %r = func.call @clamp_ui64(%c) : (tensor<4xi64>) -> tensor<4xi64>
  %cast = tensor.cast %r : tensor<4xi64> to tensor<*xi64>
  func.call @printMemrefI64(%cast) : (tensor<*xi64>) -> ()
  return
}
```

Commands (without vs. with `canonicalize`):
```console
$ mlir-opt clamp-ui64-exec.mlir --pass-pipeline='builtin.module(func.func(tosa-to-linalg),reconcile-unrealized-casts,one-shot-bufferize{bufferize-function-boundaries=true},convert-linalg-to-loops,convert-scf-to-cf,expand-strided-metadata,lower-affine,finalize-memref-to-llvm,convert-func-to-llvm,convert-arith-to-llvm,convert-cf-to-llvm,reconcile-unrealized-casts)' | mlir-runner -e main -entry-point-result=void -shared-libs=libmlir_runner_utils.so,libmlir_c_runner_utils.so
$ mlir-opt clamp-ui64-exec.mlir --pass-pipeline='builtin.module(func.func(canonicalize,tosa-to-linalg),reconcile-unrealized-casts,one-shot-bufferize{bufferize-function-boundaries=true},convert-linalg-to-loops,convert-scf-to-cf,expand-strided-metadata,lower-affine,finalize-memref-to-llvm,convert-func-to-llvm,convert-arith-to-llvm,convert-cf-to-llvm,reconcile-unrealized-casts)' | mlir-runner -e main -entry-point-result=void -shared-libs=libmlir_runner_utils.so,libmlir_c_runner_utils.so
```

### 2. Assertion failure on >64-bit integers

`clamp-ui66-assert.mlir`:
```mlir
func.func @clamp_ui66(%arg0: tensor<4xui66>) -> tensor<4xui66> {
  %0 = tosa.clamp %arg0 min_val(0 : ui66) max_val(10 : ui66) : (tensor<4xui66>) -> tensor<4xui66>
  return %0 : tensor<4xui66>
}
```

```console
$ mlir-opt clamp-ui66-assert.mlir --pass-pipeline='builtin.module(func.func(canonicalize))'
```

The analogous signed input (`tensor<4xi66>`, `min_val(0 : i66) max_val(10 : i66)`) hits the signed counterpart assertion.

## Expected behaviour

- `tosa.clamp %arg0 min_val(0 : ui64) max_val(10 : ui64)` must be preserved because `[0, 10]` is strictly narrower than `[0, 2^64 - 1]`, and `clamp-ui64-exec.mlir` must print `[0,  5,  10,  10]` both with and without `canonicalize`. Unsigned operands are meant to work: #91749 (merged 2024-06-27) added the lowering of unsigned `tosa.clamp` to linalg, and its description discusses `ui64`.
- `tosa.clamp` on `ui66` or `i66` (permitted by `Tosa_Int`, whose comment in `TosaTypesBase.td` says that the dialect "allows more types than the TOSA standard to allow for experimentation", and by `ClampOp::verify`) must not crash during canonicalization.

## Actual behaviour

For `clamp-ui64-miscompile.mlir`, `canonicalize` and `--tosa-to-linalg-pipeline` silently erase the `tosa.clamp`:
```mlir
module {
  func.func @clamp_ui64(%arg0: tensor<4xui64>) -> tensor<4xui64> {
    return %arg0 : tensor<4xui64>
  }
}
```

Running `clamp-ui64-exec.mlir` with `mlir-runner`:
- Without `canonicalize`:
```
[0,  5,  10,  10]
```
- With `canonicalize`:
```
[0,  5,  10,  100]
```

For `clamp-ui66-assert.mlir`:
```
APInt.h:1563: uint64_t llvm::APInt::getZExtValue() const: Assertion `getActiveBits() <= 64 && "Too many bits for uint64_t"' failed.
```

For the signed input (`tensor<4xi66>`):
```
APInt.h:1585: int64_t llvm::APInt::getSExtValue() const: Assertion `getSignificantBits() <= 64 && "Too many bits for int64_t"' failed.
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the high-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/high-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ClampIsNoOp`, `tosa.clamp getZExtValue`, `tosa.clamp ui64 OR unsigned canonicalize`, `tosa clamp canonicalize APInt OR bitWidth OR overflow OR int64`, and `"tosa.clamp" noop OR "no-op" OR miscompile OR wrong` on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

In `ClampIsNoOp::matchAndRewrite`, the unsigned/boolean branch converts `APInt` bounds via `getZExtValue()` and stores them in signed `int64_t`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Tosa/IR/TosaCanonicalizations.cpp#L623-L640

For `ui64`, `APInt::getMaxValue(64).getZExtValue()` returns `0xFFFFFFFFFFFFFFFFULL`, which becomes `intMax = -1` as `int64_t`. Consequently, `minClamp <= intMin && maxClamp >= intMax` evaluates to true for every `min_val = 0, max_val < 2^63` (e.g., `0 <= 0 && 10 >= -1`) and every `min_val >= 2^63, max_val = 2^64 - 1`. For `bitWidth > 64`, `APInt::getMaxValue(bitWidth).getZExtValue()` asserts `getActiveBits() <= 64`.

The signed branch right below uses `getInt()` and `APInt::getSignedMinValue(bitWidth).getSExtValue()`, which similarly asserts `getSignificantBits() <= 64` for `bitWidth > 64`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Tosa/IR/TosaCanonicalizations.cpp#L642-L657

**Possible fix direction (not tried):**

Compare `APInt` values directly instead of converting to `int64_t`: check `minVal.isMinValue() && maxVal.isMaxValue()` in the unsigned/boolean branch and `minVal.isMinSignedValue() && maxVal.isMaxSignedValue()` in the signed branch (matching `ClampOp::verify`, which already operates directly on `APInt`).

</details>
