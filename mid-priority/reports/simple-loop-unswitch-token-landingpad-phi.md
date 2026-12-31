> **Draft note (delete before filing).** Draft, not filed. F056, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: this is an LLVM IR (`opt`) bug, not an MLIR bug. Non-trivial `SimpleLoopUnswitch` emits invalid IR (`phi token`) on valid IR and causes `default<O3>` to assert. What is missing is a frontend producer: I found no frontend that emits token-typed `landingpad` exits before `-O3`.
> Note on commit: `opt` was run at `4c1d8c919dca9542fa703245445f8c8523a44d61` (2026-12-22); `SimpleLoopUnswitch.cpp` has no changes between that commit and `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28).
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][LLVM][SimpleLoopUnswitch] Non-trivial unswitching creates a phi token when cloning an exit block with a token landingpad

## LLVM version and environment

- Commit: `4c1d8c919dca9542fa703245445f8c8523a44d61` (2026-12-22; `llvm/lib/Transforms/Scalar/SimpleLoopUnswitch.cpp` is unchanged through `5905284722f1c8ac00e8a3b0561cf76463b176e9` on 2026-12-28)
- Build: `Release` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`unswitch_token_lpad.ll`:
```llvm
declare ptr @fake_personality_function()
declare void @foo()
declare void @bar()
declare void @baz()

define i32 @f(i1 %exitcond, i1 %c) personality ptr @fake_personality_function {
entry:
  br label %for.body

for.body:
  br i1 %c, label %then, label %else

then:
  call void @bar()
  br label %next

else:
  call void @baz()
  br label %next

next:
  invoke void @foo() to label %latch unwind label %never-unwind

latch:
  br i1 %exitcond, label %exit, label %for.body

exit:
  ret i32 0

never-unwind:
  %res = landingpad token catch ptr null
  call void @baz()
  resume token %res
}
```

Commands:
```console
$ opt -passes=verify -disable-output unswitch_token_lpad.ll
$ opt -passes='loop-mssa(simple-loop-unswitch<nontrivial>)' -verify-each -disable-output unswitch_token_lpad.ll
$ opt -passes='loop-mssa(simple-loop-unswitch<nontrivial>)' -disable-verify -S unswitch_token_lpad.ll
$ opt -passes='default<O3>' -disable-output unswitch_token_lpad.ll
```

This is a hand-written LLVM IR reproducer modeled after token-typed landingpad loop exits in upstream tests (such as `llvm/test/Transforms/GVN/PRE/pre-loop-load.ll`). I found no frontend that emits token-typed `landingpad` exits before `-O3`. This is an LLVM IR pass bug, not an MLIR bug.

## Expected behaviour

`SimpleLoopUnswitch` either declines to perform non-trivial unswitching when an exit block contains a `token`-typed `landingpad`, or avoids creating a `phi token` when merging cloned exit blocks. Changing the `landingpad` type from `token` to `{ ptr, i32 }` passes both `loop-mssa(simple-loop-unswitch<nontrivial>) -verify-each` and `default<O3> -verify-each`. Running `-passes=loop-simplify -verify-each` alone on `unswitch_token_lpad.ll` also succeeds.

## Actual behaviour

The input passes `-passes=verify`. Running non-trivial `SimpleLoopUnswitch` with `-verify-each` fails verification because the pass creates `phi token` nodes:

```
PHI nodes cannot have token type!
PHI nodes cannot have token type!
LLVM ERROR: Broken function found after pass "SimpleLoopUnswitchPass", compilation aborted!
```

With `-disable-verify -S`, the emitted IR contains:
```llvm
never-unwind.split.us:                            ; preds = %never-unwind.split.us.split.us, %never-unwind.split.us.split
  %.us-phi6 = phi token [ %res.us, %never-unwind.split.us.split ], [ %res.us.us, %never-unwind.split.us.split.us ]
  br label %never-unwind
...
never-unwind:                                     ; preds = %never-unwind.split.us, %never-unwind.split
  %.us-phi = phi token [ %.us-phi5, %never-unwind.split ], [ %.us-phi6, %never-unwind.split.us ]
  call void @baz()
  resume token %.us-phi
```

Under `opt -passes='default<O3>' -disable-output unswitch_token_lpad.ll`, `SimpleLoopUnswitchPass` emits the invalid `phi token` and a subsequent `loop-simplify` run aborts on an assertion in `SplitLandingPadPredecessorsImpl`:
```
BasicBlockUtils.cpp:1509: void SplitLandingPadPredecessorsImpl(BasicBlock *, ArrayRef<BasicBlock *>, const char *, const char *, SmallVectorImpl<BasicBlock *> &, DomTreeUpdater *, DominatorTree *, LoopInfo *, MemorySSAUpdater *, bool): Assertion `!LPad->getType()->isTokenTy() && "Split cannot be applied if LPad is token type. Otherwise an " "invalid PHINode of token type would be created."' failed.
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `"SimpleLoopUnswitch" landingpad token`, `"PHI nodes cannot have token type" unswitch`, `"buildClonedLoopBlocks" token` on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`isSafeForNoNTrivialUnswitching` checks exit blocks only for `CleanupPadInst` and `CatchSwitchInst`, allowing a `LandingPadInst` of `token` type:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/llvm/lib/Transforms/Scalar/SimpleLoopUnswitch.cpp#L3104-L3119

When `buildClonedLoopBlocks` clones the loop exit blocks, it unconditionally creates a merge `PHINode` of `I.getType()` for every instruction in the split exit block (including `LandingPadInst` and `CatchPadInst`), producing a `phi token`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/llvm/lib/Transforms/Scalar/SimpleLoopUnswitch.cpp#L1315-L1345

For comparison, `SplitLandingPadPredecessorsImpl` in `BasicBlockUtils.cpp` already guards against `token`-typed landingpads for the same reason:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/llvm/lib/Transforms/Utils/BasicBlockUtils.cpp#L1648-L1658

**Possible fix direction (not tried):**

Reject exit blocks whose first non-PHI instruction has a `token` (or token-like) type in `isSafeForNoNTrivialUnswitching` (or avoid cloning/merging exit blocks with token-typed landingpads in `buildClonedLoopBlocks`).

</details>
