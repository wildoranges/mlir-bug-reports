> **Draft note (delete before filing).** Draft, not filed. F055, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `--int-range-optimizations` silently miscompiles valid IR for a 32-bit `index` target (confirmed by execution). What is missing is a real producer: I found nothing upstream or in downstream frontends that creates `index.casts`/`index.castu` from `index` to `i64` with such constants.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][index] index.casts/index.castu range inference ignores 32-bit index width (miscompile in --int-range-optimizations)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`index_casts.mlir` (signed cast from `index` to `i64`):
```mlir
func.func @f() -> i64 {
  %c = index.constant 4294967295
  %r = index.casts %c : index to i64
  return %r : i64
}
func.func @main() {
  %r = func.call @f() : () -> i64
  vector.print %r : i64
  return
}
```

`index_castu.mlir` (unsigned cast from `index` to `i64`):
```mlir
func.func @f() -> i64 {
  %c = index.constant -1
  %r = index.castu %c : index to i64
  return %r : i64
}
func.func @main() {
  %r = func.call @f() : () -> i64
  vector.print %r : i64
  return
}
```

Commands (IR inspection and execution targeting 32-bit `index`):
```console
$ mlir-opt index_casts.mlir --canonicalize
$ mlir-opt index_casts.mlir --int-range-optimizations
$ mlir-opt index_casts.mlir --convert-vector-to-llvm --convert-index-to-llvm="index-bitwidth=32" --convert-arith-to-llvm="index-bitwidth=32" --convert-func-to-llvm="index-bitwidth=32" --reconcile-unrealized-casts \
  | mlir-runner -e main -entry-point-result=void -O0 -shared-libs=$LLVM_BUILD/lib/libmlir_runner_utils.so,$LLVM_BUILD/lib/libmlir_c_runner_utils.so
$ mlir-opt index_casts.mlir --int-range-optimizations --convert-vector-to-llvm --convert-index-to-llvm="index-bitwidth=32" --convert-arith-to-llvm="index-bitwidth=32" --convert-func-to-llvm="index-bitwidth=32" --reconcile-unrealized-casts \
  | mlir-runner -e main -entry-point-result=void -O0 -shared-libs=$LLVM_BUILD/lib/libmlir_runner_utils.so,$LLVM_BUILD/lib/libmlir_c_runner_utils.so
```

These are hand-written inputs. I found no upstream pass or frontend that emits `index.casts`/`index.castu` from `index` to `i64` on constants whose 32-bit and 64-bit interpretations differ.

## Expected behaviour

Because `index` may be either 32-bit or 64-bit at lowering time, `index.casts`/`index.castu` from `index` to `i64` cannot be folded to a single constant when the 32-bit and 64-bit results differ. `--canonicalize` (`CastSOp::fold` / `CastUOp::fold`) preserves the cast, and lowering with `index-bitwidth=32` produces:
- `-1` for `index_casts.mlir` (`0xFFFFFFFF` truncated to 32-bit `-1`, then sign-extended to `i64`)
- `4294967295` for `index_castu.mlir` (`-1` truncated to 32-bit `0xFFFFFFFF`, then zero-extended to `i64`)

## Actual behaviour

`--int-range-optimizations` folds both casts to the 64-bit-only constant:

`index_casts.mlir` after `--int-range-optimizations`:
```mlir
module {
  func.func @f() -> i64 {
    %c4294967295_i64 = arith.constant 4294967295 : i64
    return %c4294967295_i64 : i64
  }
  func.func @main() {
    %c4294967295_i64 = arith.constant 4294967295 : i64
    %0 = call @f() : () -> i64
    vector.print %c4294967295_i64 : i64
    return
  }
}
```

Execution with `index-bitwidth=32` (`mlir-runner`):
- `index_casts.mlir` without `--int-range-optimizations`: `-1`
- `index_casts.mlir` with `--canonicalize`: `-1`
- `index_casts.mlir` with `--int-range-optimizations`: `4294967295`
- `index_castu.mlir` without `--int-range-optimizations`: `4294967295`
- `index_castu.mlir` with `--int-range-optimizations`: `-1`

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `"inferIndexCast"`, `"index.casts" "int-range-optimizations"`, `"index.casts" range`, `"InferIntRangeInterfaceImpls" index cast` on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`inferIndexCast` in `mlir/lib/Dialect/Index/IR/InferIntRangeInterfaceImpls.cpp` unions the 64-bit and 32-bit (`indexMinWidth`) cases when casting *to* `index`, but when casting *from* `index` (`sourceType.isIndex()`) it returns `makeLikeDest(range, srcWidth, destWidth, isSigned)` directly using only the 64-bit storage width:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Index/IR/InferIntRangeInterfaceImpls.cpp#L193-L208

Both `CastSOp::inferResultRanges` and `CastUOp::inferResultRanges` delegate to `inferIndexCast`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Index/IR/InferIntRangeInterfaceImpls.cpp#L210-L224

By contrast, `foldCastOp` in `IndexOps.cpp` explicitly checks that the 64-bit cast agrees with `cast_t(trunc32(value))` when casting from `index` to an integer type wider than 32 bits:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Index/IR/IndexOps.cpp#L509-L535

**Possible fix direction (not tried):**

In `inferIndexCast`, when `sourceType.isIndex()` and `destWidth > indexMinWidth`, union `makeLikeDest(range, srcWidth, destWidth, isSigned)` with `makeLikeDest(truncRange(range, indexMinWidth), indexMinWidth, destWidth, isSigned)` (matching the 32-bit and 64-bit possibilities, as done in the cast-to-`index` branch).

</details>
