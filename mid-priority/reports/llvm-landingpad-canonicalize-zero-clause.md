> **Draft note (delete before filing).** Draft, not filed. F058, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `--canonicalize` turns verifier-accepted LLVM dialect IR into invalid IR. What is missing is a real producer: I found nothing that emits an integer-typed `llvm.mlir.zero` catch clause, and LLVM IR's verifier rejects non-pointer catch operands (`mlir-translate --mlir-to-llvmir` reports `Catch operand does not have pointer type!`), so the right fix may be to tighten `LandingpadOp::verify` instead.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][LLVM] --canonicalize replaces llvm.mlir.zero catch clause with llvm.mlir.constant, failing LandingpadOp::verify

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`landingpad.mlir`:
```mlir
llvm.func @f(%p : !llvm.ptr) attributes {personality = @__gxx_personality_v0} {
  %c = llvm.mlir.constant(0 : i32) : i32
  %z = llvm.mlir.zero : i32
  %0 = llvm.landingpad (catch %z : i32) : !llvm.struct<(ptr, i32)>
  llvm.return
}
```

Commands:
```console
$ mlir-opt landingpad.mlir -o /dev/null
$ mlir-opt landingpad.mlir --canonicalize
```

This is a hand-written input. I found no frontend or pass that emits an integer-typed catch clause on `llvm.landingpad` (pointer-typed `llvm.mlir.zero : !llvm.ptr` folds to `LLVM::ZeroAttr` rather than an integer attribute and is not affected). Note also that `mlir-translate --mlir-to-llvmir` rejects non-pointer catch operands at LLVM IR verification (`Catch operand does not have pointer type!`).

## Expected behaviour

Either `landingpad.mlir` is rejected by `LandingpadOp::verify` upfront (if non-pointer catch clauses are invalid), or `--canonicalize` preserves valid IR. Removing `%c` (so `llvm.mlir.zero : i32` is not deduplicated against an existing `llvm.mlir.constant(0 : i32)`) or using `llvm.mlir.zero : !llvm.ptr` both pass `--canonicalize`.

## Actual behaviour

`mlir-opt landingpad.mlir -o /dev/null` succeeds (exit 0), but `mlir-opt landingpad.mlir --canonicalize` replaces `%z` with `%c` and fails post-pass verification:

```
landingpad.mlir:4:8: error: clause #0 is not a known constant - null, addressof, bitcast
  %0 = llvm.landingpad (catch %z : i32) : !llvm.struct<(ptr, i32)>
       ^
landingpad.mlir:4:8: note: see current operation: %1 = "llvm.landingpad"(%0) : (i32) -> !llvm.struct<(ptr, i32)>
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `"llvm.landingpad" canonicalize`, `"is not a known constant"`, `"LandingpadOp" zero` on 2026-12-29; no report of this bug found.
- Related commit: PR #93690 added `ConstantLike` to `llvm.mlir.zero`, allowing `OperationFolder` to deduplicate scalar `llvm.mlir.zero` against `llvm.mlir.constant`.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`LLVM::ZeroOp::fold` returns `Builder::getZeroAttr(getType())` (a builtin `IntegerAttr`/`FloatAttr` zero for scalar integer/float types), falling back to `LLVM::ZeroAttr` only for types without a builtin zero attribute (such as `!llvm.ptr`):

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/LLVMIR/IR/LLVMConstantOps.cpp#L170-L175

Because `llvm.mlir.zero` is `ConstantLike` and folds to `0 : i32`, the canonicalizer's `OperationFolder` deduplicates `%z` against the existing `%c = llvm.mlir.constant(0 : i32) : i32`.

However, `LandingpadOp::verify` accepts a catch clause only if its defining op is literally `BitcastOp` of `AddressOfOp`, `ZeroOp`, or `AddressOfOp`, without checking either that catch operands have pointer type or that an `llvm.mlir.constant` holds zero:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/LLVMIR/IR/LLVMCallOps.cpp#L1040-L1064

**Possible fix direction (not tried):**

Either tighten `LandingpadOp::verify` to require pointer-typed catch operands (matching LLVM IR's verifier, which rejects non-pointer catch operands; for `!llvm.ptr`, `ZeroOp::fold` returns `LLVM::ZeroAttr` and does not collide with `llvm.mlir.constant`), or also accept an `llvm.mlir.constant` with a zero attribute if non-pointer zero catch clauses are meant to be allowed.

</details>
