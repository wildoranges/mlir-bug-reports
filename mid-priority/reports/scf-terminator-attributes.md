> **Draft note (delete before filing).** Draft, not filed. F521, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: a pass of Triton writes such a terminator and the text form loses its attribute; no pass was seen to compute something else afterwards.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][scf] Zero-result scf.forall, scf.if and scf.for drop attributes on implicit terminators

## LLVM version and environment

- Commit `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Optimized build with assertions, x86_64 Linux

## Reproducer

Save as `marked.mlir`.

```mlir
func.func @marked(%c: i1) {
  %lo = arith.constant 0 : index
  %hi = arith.constant 4 : index
  %step = arith.constant 1 : index
  scf.forall (%i) in (4) {
    scf.forall.in_parallel {} {test.parallel}
  }
  scf.if %c {
    scf.yield {test.then}
  } else {
    scf.yield {test.else}
  }
  scf.for %i = %lo to %hi step %step {
    scf.yield {ttg.partition = array<i32: 0, 1>}
  }
  return
}
```

```console
$ mlir-opt marked.mlir --mlir-print-op-generic
$ mlir-opt marked.mlir
$ mlir-opt marked.mlir | mlir-opt --mlir-print-op-generic
```

The [upstream data-flow test](https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/test/Analysis/DataFlow/test-dead-code-analysis.mlir#L203-L220) also has a zero-result `scf.if` with attributes on both yields.

## Expected behaviour

Both generic dumps should retain the four dictionaries. The custom form can omit a bare terminator. If it has attributes, the printer should spell it out, as it does for a marked yield in `scf.index_switch`.

## Actual behaviour

All commands succeed. The first generic dump contains

```text
      "scf.forall.in_parallel"() ({
      ^bb0:
      }) {test.parallel} : () -> ()
```

and the following three yields

```text
      "scf.yield"() {test.then} : () -> ()
      "scf.yield"() {test.else} : () -> ()
      "scf.yield"() {ttg.partition = array<i32: 0, 1>} : () -> ()
```

The default printer emits

```text
    scf.forall (%arg1) in (4) {
    }
    scf.if %arg0 {
    } else {
    }
    scf.for %arg1 = %c0 to %c4 step %c1 {
    }
```

All four terminators are present again in the last dump, each without its dictionary. Removing just the dictionaries from the input makes both generic dumps identical.

I also reproduced the loss on the generic output of Triton's partition scheduling pass for `@optimize_broadcast` in `test/TritonGPU/partition-scheduling.mlir` (Triton `bc04fcf55a05`). The pass added `ttg.partition` to the loop yield. Printing that output with the LLVM build above and reading it back with `--allow-unregistered-dialect` removed the attribute.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

I searched llvm/llvm-project issues and PRs on 2026-12-29 for `"scf.yield" "printBlockTerminators"`, `"scf.for" "scf.yield" discardable`, `"scf.if" "scf.yield" attr round`, `"scf.forall.in_parallel" attribute printer` and `"SingleBlockImplicitTerminator" discardable`. #210571 concerns attributes of an affine loop during rewriting. I found no report of these SCF printing losses.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary>Source and possible fix</summary>

[ForallOp](https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SCF/IR/SCF.cpp#L1202-L1205) and [ForOp](https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SCF/IR/SCF.cpp#L531-L534) decide whether to print terminators from the result count and initial values, respectively. [IfOp](https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SCF/IR/SCF.cpp#L2238-L2259) shares one flag between both branches. When it is false, [the block printer](https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/IR/AsmPrinter.cpp#L3970-L3977) skips the whole terminator.

The parsers then supply bare terminators in [forall](https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SCF/IR/SCF.cpp#L1294-L1296), [if](https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SCF/IR/SCF.cpp#L2220-L2230) and [for](https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SCF/IR/SCF.cpp#L587-L590).

A shared helper could retain the existing checks and also print a terminator when it has attributes, following the [generated printer](https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/tools/mlir-tblgen/OpFormatGen.cpp#L2484-L2499). Check each nonempty branch independently. I have not compiled this change.

</details>
