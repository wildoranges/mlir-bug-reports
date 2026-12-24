# Bugs in projects built on MLIR

Six entries, F286–F289, F326 and F327: five in IREE and one in torch-mlir. Two were fixed by someone else before a draft was written; the other four have drafts here.
**Nothing here is filed**; when one is, its number goes in the last column. Each draft names the version it was checked on, and the source files were also compared with
`main` on 2026-12-22 or 23. The issues and PRs named here and in the drafts were read again on 2026-12-24.

The drafts were written with AI. IREE asks everyone who files an issue to understand the problem and to have checked every part that AI wrote (its AI tool
policy), so each draft is read and re-run before it is filed.

| F-ID | Draft | Goes to | As | Why | Filed |
|---|---|---|---|---|---|
| F289 | [torch-mlir/scalar-float-comparisons-nan.md](torch-mlir/scalar-float-comparisons-nan.md) | torch-mlir | issue | silently wrong result of `NonMaxSuppression` for boxes with zero area, without a NaN in the input; three CHECK lines have the present predicates |  |
| F326 | [iree/issue-22717-comment.md](iree/issue-22717-comment.md) | iree #22717 (and a [comment](../upstream-comments/242196.md) on llvm-project PR #242196) | comment | cause of an open issue: a plain f16 matmul does not compile for the default Vulkan target; the llvm-project pull request converts its i8 case, but not the f16 one |  |
| F288 | [iree/flow-canonicalization-unranked-tensor.md](iree/flow-canonicalization-unranked-tensor.md) | iree | issue | assertion; unranked tensors are hardly supported |  |
| F287 | [iree/demote-types-drop-scalable-dims.md](iree/demote-types-drop-scalable-dims.md) | iree | issue | a normal compilation does not get there |  |

## Fixed before a draft was written

Both are bugs of IREE that someone else fixed. There is nothing to file.

| F-ID | Bug | Fixed by | How it was checked |
|---|---|---|---|
| F286 | With --iree-opt-data-tiling, a matmul with dynamic shapes fails to compile (an empty padding loop becomes affine.delinearize_index with basis 0) | iree-org/iree PR #25367, merged 2026-12-14 | The patch was applied to `d7527a5cff72` on 2026-12-22 and both programs compiled; without it they still fail. iree-org/iree #25118, the report of someone else, is still open and could be told. |
| F327 | IREE keeps a linalg.matmul with an empty reduction dimension, and iree-flow-annotate-dispatches then asserts | iree-org/iree PR #25473, merged 2026-12-16 | The nightly 3.15.0rc20261216, just before the merge, crashes; 3.16.0rc20261217 and 3.16.0rc20261223 compile the program. The assertion is still there when the pass is run alone. |
