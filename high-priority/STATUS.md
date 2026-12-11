# High-priority bugs: reporting and fix status

Last checked: 2026-12-11; F002, F004, F007 and F009 were filed the same day. Each report was re-run on
`llvm-project` `main` @ `0ce2d14e6179` (Release + assertions) and the issues and PRs below were read on GitHub the same
day. "Reports by others" lists issues about the same bug that someone
other than me filed; I record their progress here too.

| ID | Bug | My issue | Reports by others | Fix | On `0ce2d14e` | Next step |
|---|---|---|---|---|---|---|
| F001 | [transfer_write lowering drops enclosing vector.mask](reports/transfer-write-lowering-drops-enclosing-vector-mask.md) | not filed | — | [PR #244300](https://github.com/llvm/llvm-project/pull/244300) by FedericoBruzzone, merged 2026-11-26 | fixed | none |
| F002 | [Min/max reduction neutral values assume the float format has inf/NaN](reports/float-reduction-neutral-value-assumes-an-llvm.md) | [#251390](https://github.com/llvm/llvm-project/issues/251390), filed 2026-12-11, open | — | — | reproduces | wait for triage |
| F003 | [scf.while does not copy tensors yielded from the "after" region back to the "before" region](reports/bufferization-scf-while-yield-copy.md) | [#246245](https://github.com/llvm/llvm-project/issues/246245), open | — | [PR #246646](https://github.com/llvm/llvm-project/pull/246646) by CoTinker, open; on 2026-11-30 matthias-springer posted two inputs that the PR regresses, no update since | reproduces | follow the PR |
| F004 | [ConvertSelectionOpToSelect erases a selection with live results](reports/convertselectionoptoselect-erases-a-selection-with-live-results.md) | [#251391](https://github.com/llvm/llvm-project/issues/251391), filed 2026-12-11, open | — | — | reproduces | wait for triage |
| F005 | [sparse_tensor.lvl getSpeculatability asserts level index < dimension rank](reports/sparse-lvl-speculatability-assert.md) | not filed (already reported) | [#246009](https://github.com/llvm/llvm-project/issues/246009) by shuaiting-li, open (I linked the campaign thread there) | [PR #246028](https://github.com/llvm/llvm-project/pull/246028) by shuaiting-li, open; reviewed by aartbik on 2026-11-25, branch updated 2026-11-27 | reproduces | follow the PR |
| F006 | [insert_slice canonicalization of a tensor.cast source changes which unit dim is dropped](reports/tensor-insert-slice-cast-folder-wrong-dropped-dim.md) | [#246244](https://github.com/llvm/llvm-project/issues/246244), open | — | [PR #246385](https://github.com/llvm/llvm-project/pull/246385) by CoTinker, open; review comment by kazutakahirata on 2026-11-26, author pinged on 2026-12-07 | reproduces | follow the PR |
| F007 | [tensor.cast canonicalization folds a dynamic extract_slice into a statically out-of-bounds one](reports/tensor-cast-extract-slice-fold-out-of-bounds.md) | [#251392](https://github.com/llvm/llvm-project/issues/251392), filed 2026-12-11, open | — | — | reproduces | wait for triage |
| F008 | [tosa-convert-integer-type-to-signless drops unsignedness of tosa.cast inputs](reports/tosa-signless-cast-input-unsigned.md) | [#246247](https://github.com/llvm/llvm-project/issues/246247), closed 2026-11-28 | — | [PR #245666](https://github.com/llvm/llvm-project/pull/245666) by lhutton1, merged 2026-11-27: `tosa.cast` on an unsigned input now requires `input_unsigned` | input rejected by the verifier | none |
| F009 | [transpose(broadcast) fold lacks a scalable-vector guard](reports/transpose-broadcast-fold-lacks-a-scalable-vector.md) | [#251394](https://github.com/llvm/llvm-project/issues/251394), filed 2026-12-11, open | — | — | reproduces | wait for triage |

## How the list is kept

- **Reproduction**: every report is executed as written on a fresh build of `main`. A report counts as fixed when its
  commands no longer show the failure, and the cause (a merged PR) is named.
- **Reports by others**: all MLIR issues and PRs opened since the list went public (2026-11-17) are compared with these
  bugs, and the key function names of each report are searched across all of llvm-project's issues and PRs. On
  2026-12-11 the only report by someone else was #246009 (F005).
- Fixes found upstream for lower-priority entries are noted in the Note column of
  [lower-priority/README.md](../lower-priority/README.md).
