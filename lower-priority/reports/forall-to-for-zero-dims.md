> Draft, not filed. I do not plan to file it unless someone asks. F461.
> Lower because no pipeline was found that runs `scf-forall-to-for`, and nothing was found that creates an `scf.forall` without dimensions. `--canonicalize` removes such a loop.
> [F304](forall-to-parallel-zero-dims.md) is the same input in `scf-forall-to-parallel`, which gives invalid IR. The two have different code; if one is filed, file both and link them.

# [fuzzer-found][mlir][scf] scf-forall-to-for asserts on an scf.forall without dimensions

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`forall.mlir`:
```mlir
func.func private @callee()

func.func @no_iters() {
  scf.forall () in () {
    func.call @callee() : () -> ()
  }
  return
}
```

Command:
```console
$ mlir-opt forall.mlir --pass-pipeline='builtin.module(func.func(scf-forall-to-for))'
```

This is `@two_iters` of `mlir/test/Dialect/SCF/forall-to-for.mlir` without its two dimensions.

- `transform.loop.forall_to_for` calls the same function and gives the same assertion.
- `@inline_empty_loop_with_empty_mapping` of `mlir/test/Dialect/SCF/canonicalize.mlir`, unmodified, gives it after `one-shot-bufferize{bufferize-function-boundaries}`.

## Expected behaviour

The body runs once. `mlir-opt forall.mlir --canonicalize` gives that: only the call is left.

## Actual behaviour

```
mlir-opt: llvm/include/llvm/ADT/SmallVector.h:327: reference llvm::SmallVectorTemplateCommon<mlir::scf::ForOp>::back() [T = mlir::scf::ForOp]: Assertion `!empty()' failed.
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `forallToForLoop`, `scf-forall-to-for`, `scf.forall zero dimensions crash`, `ForallToFor assertion empty loops`, `transform.loop.forall_to_for crash` on 2026-12-28; no report of this bug found.
- Issue #108164 (closed) was another crash of this pass, on a loop with `shared_outs`.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`forallToForLoop` takes the last loop of the nest without looking whether there is one:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SCF/Transforms/ForallToFor.cpp#L38-L51

`buildLoopNest` documents that it creates no loop if there are no bounds:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SCF/IR/SCF.cpp#L833-L842

The verifier of `scf.forall` accepts a loop without dimensions, and `canonicalize.mlir` has tests for it.

**Possible fix direction (not tried):**

Inline the body in place of the op when there are no dimensions, as the canonicalization does.

</details>
