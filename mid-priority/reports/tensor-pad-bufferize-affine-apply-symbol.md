> **Draft note (delete before filing).** Draft, not filed. F102, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `--one-shot-bufferize` emits invalid IR on valid input, but the reproducer is hand-written and no upstream producer was found that pads a dynamic-result `tensor.pad` by an `affine.for` induction variable.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][Tensor] one-shot-bufferize builds an all-symbol affine.apply from affine.for induction variables when bufferizing tensor.pad

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`pad.mlir`:
```mlir
func.func @pad_with_affine_iv(%src: tensor<4xf32>, %out: memref<4xf32>) {
  %cst = arith.constant 0.0 : f32
  %c0 = arith.constant 0 : index
  affine.for %i = 0 to 4 {
    %padded = tensor.pad %src low[%i] high[0] {
    ^bb0(%idx: index):
      tensor.yield %cst : f32
    } : tensor<4xf32> to tensor<?xf32>
    %v = tensor.extract %padded[%c0] : tensor<?xf32>
    memref.store %v, %out[%i] : memref<4xf32>
  }
  return
}
```

Command:
```console
$ mlir-opt pad.mlir --one-shot-bufferize
```

This reproducer is hand-written; `mlir-opt pad.mlir -o /dev/null` verifies cleanly.

## Expected behaviour

`--one-shot-bufferize` bufferizes `tensor.pad` into valid IR. Replacing `affine.for` with an equivalent `scf.for` (`scf.for %i = %c0 to %c4 step %c1`) succeeds with exit code 0.

## Actual behaviour

`--one-shot-bufferize` fails verification with:

```
pad.mlir:5:15: error: dimensional operand cannot be used as a symbol
    %padded = tensor.pad %src low[%i] high[0] {
              ^
pad.mlir:5:15: note: see current operation: %7 = "affine.apply"(%5, %arg2, %6) <{map = affine_map<()[s0, s1, s2] -> (s0 + s1 + s2)>}> : (index, index, index) -> index
```

With `--verify-each=false`, the pass succeeds (exit 0) and leaves that invalid `affine.apply` in the output, while the buffer allocation immediately after it computes the same padded size with a valid dimensional map (`affine_map<(d0) -> (d0 + 4)>(%arg2)`).

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `PadOpInterface bufferize affine` and `tensor.pad bufferize "dimensional operand"`, and checked commits to `mlir/lib/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.cpp` since 2026-11-16 on 2026-12-29; no report of this bug found.
- Related: #128289 added the `affine.apply` verifier check that rejects dimensional operands in symbol positions; #235064, #235527, and #238199 are distinct call sites in other passes exposed by the same verifier rule.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

When computing dynamic result dimensions in `PadOpInterface::bufferize`, the code binds all three operands (`srcDim`, `lowPad`, `highPad`) as affine symbols and builds `affine.apply` directly:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.cpp#L800-L812

If `lowPad` or `highPad` is an `affine.for` (or `affine.parallel`) induction variable, it is a valid `index` operand to `tensor.pad`, but placing it in a symbol position (`s1` or `s2`) violates the `affine.apply` verifier rule enforced since #128289.

**Possible fix direction (not tried):**

Use `bindDims` (`d0 + d1 + d2`) or `affine::makeComposedAffineApply` (which accepts dimensional operands and legalizes dim/symbol positions), or compute the sum with `arith::AddIOp`.

</details>
