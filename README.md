# MLIR bug reports

Bugs in MLIR, plus three in LLVM IR passes and 21 in projects built on MLIR (IREE, torch-mlir, Triton), found with an automated MLIR testing tool that I
am developing, or by reading the code while working on it; some of the steps use AI. Discussion: https://discourse.llvm.org/t/92920

There are 655 entries, F001–F655, for 653 distinct bugs: F109 is the same bug as F108, and F173 the same as F107.

- [high-priority/](high-priority/README.md): 109 entries and 105 reports (F135 and F208 share one, and so do F302 and F303; F295 was fixed before it was written up, and F306 is already reported upstream as #237353). [STATUS.md](high-priority/STATUS.md) tracks their upstream issues and fixes, including reports of the same bug by other people; last checked 2026-12-29 (as of that date, 5 fixed upstream; 24 open issues, 14 of them with an open fix PR; 1 closed issue, F002, with one of its two cases left; 77 drafts not filed yet, one of them, F267, with an open fix PR by someone else).
- [mid-priority/](mid-priority/README.md): 98 bugs that use the dialects in the canonical way and clearly misbehave in a
  pass real pipelines run, but for which I found no producer of the input. Not filed; see the handling note there.
- [lower-priority/](lower-priority/README.md): the other 406, one line each, also as CSV, and 117 draft reports.
  I do not plan to file them unless someone asks.
- [downstream/](downstream/README.md): 18 entries for other projects, 16 for IREE (2 of them already fixed) and 2 for torch-mlir.
- [filed-earlier/](filed-earlier/README.md): 24 bugs from before this repository existed, found by an earlier pipeline and filed in October and
  November 2026, in 17 issues at `llvm-project` and Triton. 13 are fixed, 8 have an open fix PR.

Mid- and lower-priority entries F010–F115 were reproduced on `llvm-project` `main` `8445b527` (2026-11-16), or on `a60677dc`
(2026-11-12) where a test pass or `opt` is needed; F116–F182 on `0ce2d14e6179` (2026-12-11); F183–F214 on `9c9fd7bb3d83`
(2026-12-19); F215–F229 on `f4f536f5fc51` (2026-12-20); F168 and F230–F274 on `4c1d8c919dca` and F275–F332, F357–F359 and F360–F401 on `d2441c0cada6`
(both 2026-12-22); F402–F655 on `5905284722f1` (2026-12-28). F284, F285 and F295 were fixed before and no longer reproduce there. The entries for other projects (F286–F289, F326, F327, F497, F499, F512, F602, F603, F604, F622, F623, F624, F625, F628, F652) name the version
in their draft or row. F333–F356 were reproduced in October and November 2026, on the commits named in their list. The Note column says otherwise where it applies.

