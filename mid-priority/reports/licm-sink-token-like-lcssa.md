> **Draft note (delete before filing).** Draft, not filed. F057, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: this is an LLVM IR (`opt`) bug, not an MLIR bug. `loop-mssa(licm)` asserts on the unmodified upstream LCSSA test `llvm/test/Transforms/LCSSA/token-like-live-out.ll`. However, `default<O3>` does not crash on this input, and no upstream frontend currently produces `target("amdgpu.stridemark")`.
> Note on commit: `opt` was run at `4c1d8c919dca9542fa703245445f8c8523a44d61` (2026-12-22); `LICM.cpp` and `LCSSA.cpp` have no changes between that commit and `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28).
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][LLVM][LICM] sink() asserts on a live-out token-like value without an LCSSA PHI

## LLVM version and environment

- Commit: `4c1d8c919dca9542fa703245445f8c8523a44d61` (2026-12-22; `llvm/lib/Transforms/Scalar/LICM.cpp` and `llvm/lib/Transforms/Utils/LCSSA.cpp` are unchanged through `5905284722f1c8ac00e8a3b0561cf76463b176e9` on 2026-12-28)
- Build: `Release` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

Unmodified upstream test `llvm/test/Transforms/LCSSA/token-like-live-out.ll`:
```llvm
define void @target_type_live_out() {
entry:
  br label %loop

loop:
  %idx = phi i32 [ 0, %entry ], [ %idx.next, %loop ]
  %token = call target("amdgpu.stridemark") @llvm.ssa.copy(target("amdgpu.stridemark") poison)
  %idx.next = add i32 %idx, 1
  %continue = icmp slt i32 %idx.next, 100
  br i1 %continue, label %loop, label %exit

exit:
  %use = call target("amdgpu.stridemark") @llvm.ssa.copy(target("amdgpu.stridemark") %token)
  ret void
}
```

Commands:
```console
$ opt -passes='lcssa,verify' -verify-loop-lcssa -disable-output token-like-live-out.ll
$ opt -passes='loop-mssa(licm)' -disable-output token-like-live-out.ll
```

This is an unmodified upstream LLVM test (`llvm/test/Transforms/LCSSA/token-like-live-out.ll`, added by PR #210816). Note that `opt -passes='default<O3>'` does not crash on this input, and no upstream frontend currently produces `target("amdgpu.stridemark")`. This is an LLVM IR pass bug, not an MLIR bug.

## Expected behaviour

`opt -passes='lcssa,verify' -verify-loop-lcssa` accepts the input as valid LCSSA form (since PR #210816, LCSSA intentionally leaves token-like values live-out without an LCSSA PHI). `LICM` should either skip sinking token-like values or handle non-PHI out-of-loop users without asserting.

## Actual behaviour

`opt -passes='loop-mssa(licm)' -disable-output token-like-live-out.ll` aborts with an assertion failure inside `sink()` (called from `llvm::sinkRegion`):

```
Casting.h:573: decltype(auto) llvm::cast(From *) [To = llvm::PHINode, From = llvm::Instruction]: Assertion `isa<To>(Val) && "cast<Ty>() argument of incompatible type!"' failed.
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `LICM sink "isTokenLikeTy"`, `LICM sink token LCSSA`, `"amdgpu.stridemark" LICM` on 2026-12-29; no report of this LICM crash found.
- Related: PR #210816 (merged 2026-07-20) made LCSSA skip token-like values; open issue #156651 is a related crash in `loop-deletion` (`deleteDeadLoop`) from assuming live-out values always have LCSSA PHIs.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`LCSSA` deliberately skips instructions whose type satisfies `isTokenLikeTy()`, leaving them live-out of loops without LCSSA PHI nodes:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/llvm/lib/Transforms/Utils/LCSSA.cpp#L428-L433

In `LICM.cpp`, `sinkRegion` calls `sink(I, Deps, CurLoop)` without excluding token-like values:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/llvm/lib/Transforms/Scalar/LICM.cpp#L567-L574

Inside `sink()`, both user-iteration loops assume every out-of-loop user is an LCSSA `PHINode` and perform an unchecked `cast<PHINode>(User)`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/llvm/lib/Transforms/Scalar/LICM.cpp#L1331-L1333
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/llvm/lib/Transforms/Scalar/LICM.cpp#L1390-L1398

**Possible fix direction (not tried):**

Guard `sink()` (or `sinkRegion` / `isNotUsedOrFoldableInLoop`) against `I.getType()->isTokenLikeTy()`, or handle non-PHI out-of-loop users directly if sinking token-like instructions is ever desired.

</details>
