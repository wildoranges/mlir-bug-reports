# MLIR bug reports

MLIR bugs, plus two in LLVM IR passes, found by an automated MLIR testing tool that I am developing; some of its steps
use AI. Discussion: https://discourse.llvm.org/t/92920

- [high-priority/](high-priority/README.md): 17 bugs with full reports. [STATUS.md](high-priority/STATUS.md) tracks their upstream issues and fixes, including reports of the same bug by other people; last checked 2026-12-19 on `llvm-project` `main` @ `9c9fd7bb3d83` (3 fixed upstream; 9 open issues, 4 of them with an open fix PR). Five more were filed on 2026-12-22.
- [mid-priority/](mid-priority/README.md): 29 bugs that use the dialects in the canonical way and clearly misbehave in a
  pass real pipelines run, but for which I found no producer of the input. Not filed; see the handling note there.
- [lower-priority/](lower-priority/README.md): the other 198, one line each, also as CSV, and 42 draft reports.
  I do not plan to file them unless someone asks.

Mid- and lower-priority entries F010–F115 were reproduced on `llvm-project` `main` `8445b527` (2026-11-16), or on `a60677dc`
(2026-11-12) where a test pass or `opt` is needed; F116–F182 on `0ce2d14e6179` (2026-12-11); F183–F214 on `9c9fd7bb3d83`
(2026-12-19); F215–F229 on `f4f536f5fc51` (2026-12-20); F231–F255 on `4c1d8c919dca` (2026-12-22). The Note column says otherwise
where it applies.
