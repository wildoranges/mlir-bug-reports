> **Draft note (delete before filing).** Draft, not filed. F562, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `--inline` / `--canonicalize` produces verifier-invalid IR from a valid, UB-free program with a runtime-guarded specialized branch. The input is hand-written rather than extracted from an existing frontend, which places it in mid.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][Tensor] FoldStaticPadding emits verifier-invalid tensor.pad when constant padding disagrees with a static output dimension

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

Minimal reproducer (`guarded-pad.mlir`):
```mlir
func.func @guarded_pad(%src: tensor<4x4xf32>, %cond: i1, %pad: f32) -> tensor<?x?xf32> {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %res = scf.if %cond -> (tensor<?x?xf32>) {
    %p = tensor.pad %src low[0, %c1] high[%c2, 0] {
    ^bb0(%i: index, %j: index):
      tensor.yield %pad : f32
    } : tensor<4x4xf32> to tensor<10x?xf32>
    %c = tensor.cast %p : tensor<10x?xf32> to tensor<?x?xf32>
    scf.yield %c : tensor<?x?xf32>
  } else {
    %c = tensor.cast %src : tensor<4x4xf32> to tensor<?x?xf32>
    scf.yield %c : tensor<?x?xf32>
  }
  return %res : tensor<?x?xf32>
}
```

Command:
```console
$ mlir-opt guarded-pad.mlir --canonicalize
```

This also arises naturally from inlining a valid, UB-free function with a runtime-guarded specialized branch (`inline-specialized-pad.mlir`):
```mlir
func.func private @pad_specialized(%src: tensor<4x4xf32>, %h: index, %l: index, %pad: f32) -> tensor<?x?xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c6 = arith.constant 6 : index
  %h_copy = scf.for %i = %c0 to %h step %c1 iter_args(%v = %c0) -> (index) {
    %n = arith.addi %v, %c1 : index
    scf.yield %n : index
  }
  %is6 = arith.cmpi eq, %h_copy, %c6 : index
  %res = scf.if %is6 -> (tensor<?x?xf32>) {
    %p = tensor.pad %src low[0, %l] high[%h, 0] {
    ^bb0(%i: index, %j: index):
      tensor.yield %pad : f32
    } : tensor<4x4xf32> to tensor<10x?xf32>
    %c = tensor.cast %p : tensor<10x?xf32> to tensor<?x?xf32>
    scf.yield %c : tensor<?x?xf32>
  } else {
    %p = tensor.pad %src low[0, %l] high[%h, 0] {
    ^bb0(%i: index, %j: index):
      tensor.yield %pad : f32
    } : tensor<4x4xf32> to tensor<?x?xf32>
    scf.yield %p : tensor<?x?xf32>
  }
  return %res : tensor<?x?xf32>
}

func.func @caller(%src: tensor<4x4xf32>, %pad: f32) -> tensor<?x?xf32> {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %r = func.call @pad_specialized(%src, %c2, %c1, %pad) : (tensor<4x4xf32>, index, index, f32) -> tensor<?x?xf32>
  return %r : tensor<?x?xf32>
}
```

Command:
```console
$ mlir-opt inline-specialized-pad.mlir --inline
```

## Expected behaviour

`--canonicalize` and `--inline` succeed and preserve valid IR. In `FoldStaticPadding`, if folding constant padding operands into `static_low`/`static_high` contradicts a static output dimension (e.g. in an unreachable specialized branch), the pattern should not fold that dimension (or should return failure).

## Actual behaviour

```
guarded-pad.mlir:5:10: error: specified type 'tensor<10x5xf32>' does not match the inferred type 'tensor<6x5xf32>'
    %p = tensor.pad %src low[0, %c1] high[%c2, 0] {
         ^
guarded-pad.mlir:5:10: note: see current operation: 
%2 = "tensor.pad"(%arg0) <{operandSegmentSizes = array<i32: 1, 0, 0>, static_high = array<i64: 2, 0>, static_low = array<i64: 0, 1>}> ({
^bb0(%arg3: index, %arg4: index):
  "tensor.yield"(%arg2) : (f32) -> ()
}) : (tensor<4x4xf32>) -> tensor<10x5xf32>
```

The same verifier error occurs with `mlir-opt inline-specialized-pad.mlir --inline`. Running `mlir-opt inline-specialized-pad.mlir --inline='default-pipeline='` succeeds and produces valid IR with `%c2` inlined into the dead `scf.if` branch; `--canonicalize` then fails verification. Changing `%c2` to `6` in either reproducer succeeds.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `"FoldStaticPadding"`, `"tensor.pad" "does not match the inferred type" canonicalize`, `"FoldStaticPadding" static`, `"tensor.pad" canonicalize "specified type"` on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`FoldStaticPadding::matchAndRewrite` folds constant dynamic padding operands into `staticLow`/`staticHigh`, and when `outputDims[i]` is already static it copies `outputDims[i]` into `newOutDims` without verifying that `inputDims[i] + staticLow[i] + staticHigh[i] == outputDims[i]`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Tensor/IR/TensorOps.cpp#L3699-L3713

When another dimension becomes static (`newOutDims != outputDims`), a new `tensor.pad` is created with the folded static padding and the original static output dimension:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Tensor/IR/TensorOps.cpp#L3724-L3727

`PadOp::verify()` then rejects the newly created op because the inferred dimension (`4 + 0 + 2 = 6`) disagrees with the specified static dimension (`10`).

**Possible fix direction (not tried):**

In `FoldStaticPadding`, when `outputDims[i]` is static and `inputDims[i]`, `staticLow[i]`, `staticHigh[i]` are all static, check that `inputDims[i] + staticLow[i] + staticHigh[i] == outputDims[i]`. If not, either skip folding that dimension's dynamic padding operands or return `failure()`.

</details>
