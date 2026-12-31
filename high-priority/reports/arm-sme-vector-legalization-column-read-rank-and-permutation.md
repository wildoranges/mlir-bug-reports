> **Draft note (delete before filing).** Draft, not filed. F597, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High: `arm-sme-vector-legalization` is a registered pass (run by IREE's CPU pipeline when targeting AArch64 `+sme`), and on a transposed `permutation_map` it silently exits 0 while emitting code byte-identical to an identity map (wrong elements plain in the output); on rank > 2 memrefs (an unmodified upstream test split) it emits invalid IR.
> Against it: upstream only includes this pass in the test pipeline `test-lower-to-arm-sme` (no registered upstream production pipeline runs it), and no real program triggering this was found. For the transposed `permutation_map` case: it was not executed (verified by reading the generated IR); no upstream pass was found that produces this form (the input is modified from an upstream test); and IREE decomposes transposed transfer maps ahead of this pass (read from source, not run). For the rank > 2 case: it is a clean verifier error, not a crash or wrong result, and the upstream test targets a pass that collapses trailing unit dimensions, after which this pattern no longer matches. Open PR #254234 modifies the same pattern for out-of-bounds padding and does not check memref rank or `permutation_map`.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][ArmSME] arm-sme-vector-legalization lowers scalable column vector.transfer_read without checking memref rank or permutation_map (invalid IR or silent wrong elements)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

Caveats up front: upstream only runs `arm-sme-vector-legalization` in the test pipeline `--test-lower-to-arm-sme` (IREE's LLVMCPU pipeline runs it for AArch64 `+sme` targets, but no real program triggering this was found). For the transposed-map case below, the wrong result is deduced by reading the emitted IR rather than executing on Arm SME hardware, no upstream pass was found that produces such a read, and IREE decomposes transposed transfer maps earlier in its pipeline. For the rank > 2 case, the input comes from a test meant for a unit-dim-collapsing transform after which this pattern no longer matches, and the failure is a verifier error.

### Case 1: memref rank > 2 (invalid IR)

`rank-4.mlir` is split 1 of `mlir/test/Dialect/Vector/vector-transfer-collapse-inner-most-dims.mlir`, unmodified (the failing function is the second one, reading `vector<[8]x1xf32>` from `memref<?x?x8x1xf32>`):

```mlir
func.func @contiguous_inner_most_outer_dim_dyn_scalable_inner_dim(%i: index, %ii: index, %memref: memref<?x?x8x1xf32>) -> vector<[8]x1xf32> {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %v = vector.transfer_read %memref[%i, %ii, %c0, %c0], %pad {in_bounds = [true, true]} : memref<?x?x8x1xf32>, vector<[8]x1xf32>
  return %v : vector<[8]x1xf32>
}
```

Commands:
```console
$ mlir-opt --pass-pipeline='builtin.module(arm-sme-vector-legalization)' rank-4.mlir
$ mlir-opt --test-lower-to-arm-sme rank-4.mlir
```

### Case 2: 2D memref with transposed `permutation_map` (silent wrong elements)

`transposed.mlir` is `@xfer_read_scalable_column` of `mlir/test/Dialect/ArmSME/vector-legalization.mlir` with only `permutation_map = affine_map<(d0, d1) -> (d1, d0)>` added:

```mlir
func.func @xfer_read_scalable_column(%a: index, %b: index, %pad: f32, %src: memref<?x?xf32>) -> (vector<[4]x1xf32>) {
  %read = vector.transfer_read %src[%a, %b], %pad {permutation_map = affine_map<(d0, d1) -> (d1, d0)>} : memref<?x?xf32>, vector<[4]x1xf32>
  return %read : vector<[4]x1xf32>
}
```

Command:
```console
$ mlir-opt --pass-pipeline='builtin.module(arm-sme-vector-legalization)' transposed.mlir
```

Control: the unmodified `@xfer_read_scalable_column` (with the default identity permutation map).

## Expected behaviour

`LowerColumnTransferReadToLoops` should either handle memref rank > 2 and non-identity `permutation_map` according to the semantics of `vector.transfer_read`, or fail to match when the memref is not 2D or the permutation map is not an identity map (as it already does for tensor semantics, non-unit trailing dim, non-scalable leading dim, and masked reads).

For `transposed.mlir`, `permutation_map = (d0, d1) -> (d1, d0)` maps vector dim 0 to memref dim 1, so the loop should step along dim 1 (`%src[%a, %b + iv]`), reading across a row. With `%src[r, c] = 10*r + c`, `%a = 1`, `%b = 2`, `vscale = 1`, and an in-bounds buffer, the 4 elements should be `12, 13, 14, 15`.

## Actual behaviour

### Case 1 (rank > 2)

Both `--pass-pipeline='builtin.module(arm-sme-vector-legalization)'` and `--test-lower-to-arm-sme` fail verification with exit code 1:

```
rank-4.mlir:31:8: error: 'memref.load' op invalid number of indices for accessed memref, expected 4 but got 2
  %v = vector.transfer_read %memref[%i, %ii, %c0, %c0], %pad {in_bounds = [true, true]} : memref<?x?x8x1xf32>, vector<[8]x1xf32>
       ^
rank-4.mlir:31:8: note: see current operation: %9 = "memref.load"(%arg2, %8, %arg1) <{invariant = false, nontemporal = false}> : (memref<?x?x8x1xf32>, index, index) -> f32
```

With `--verify-each=false`, the pass exits 0 leaving the invalid 2-index `memref.load` (which also adds the loop induction variable to `%arg0`, dim 0, rather than dim 2).

### Case 2 (transposed `permutation_map`)

The pass exits 0 with no diagnostic and emits IR **byte-identical** to the identity-map control:

```mlir
module {
  func.func @xfer_read_scalable_column(%arg0: index, %arg1: index, %arg2: f32, %arg3: memref<?x?xf32>) -> vector<[4]x1xf32> {
    %cst = arith.constant dense<0.000000e+00> : vector<[4]xf32>
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c0 = arith.constant 0 : index
    %vscale = vector.vscale
    %c4_vscale = arith.muli %vscale, %c4 : index
    %0 = scf.for %arg4 = %c0 to %c4_vscale step %c1 iter_args(%arg5 = %cst) -> (vector<[4]xf32>) {
      %2 = arith.addi %arg4, %arg0 : index
      %3 = memref.load %arg3[%2, %arg1] : memref<?x?xf32>
      %4 = vector.insert %3, %arg5 [%arg4] : f32 into vector<[4]xf32>
      scf.yield %4 : vector<[4]xf32>
    }
    %1 = vector.shape_cast %0 : vector<[4]xf32> to vector<[4]x1xf32>
    return %1 : vector<[4]x1xf32>
  }
}
```

Because it adds `%arg4` to `%arg0` (dim 0) instead of `%arg1` (dim 1), for the in-bounds example above it loads `12, 22, 32, 42` instead of `12, 13, 14, 15`. (The missing `in_bounds`/padding handling is a separate issue addressed by open PR #254234; the example above is fully in-bounds.)

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `LowerColumnTransferReadToLoops`, `"arm-sme-vector-legalization" "transfer_read"`, `arm-sme-vector-legalization permutation_map`, `arm-sme-vector-legalization memref.load`, and checked commits to `VectorLegalization.cpp` on 2026-12-29; no report of this bug found.
- Open PR #254234 (`[mlir][ArmSME] Pad out-of-bounds column reads lowered to loops`) modifies `LowerColumnTransferReadToLoops` to handle `in_bounds` and padding, but its diff does not add a memref rank or `permutation_map` check, so neither case here is fixed by it.
- Merged PR #245014 rejected masked reads in the same pattern.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`LowerColumnTransferReadToLoops::matchAndRewrite` checks tensor semantics, vector rank, trailing dim size, scalable dims, and mask, but never checks `readOp.getShapedType().getRank()` or `readOp.getPermutationMap()`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/ArmSME/Transforms/VectorLegalization.cpp#L942-L966

It then unconditionally indexes `readOp.getIndices()[0]` and `readOp.getIndices()[1]`, adds the loop induction variable to index 0, and builds a 2-index `memref.load`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/ArmSME/Transforms/VectorLegalization.cpp#L995-L1000

(Other transfer rewrite patterns in `VectorLegalization.cpp` check `permutation_map`; `LowerColumnTransferReadToLoops` is the only one that does not.)

**Possible fix direction (not tried):**

Reject the op when the source memref rank is not 2 or `!readOp.getPermutationMap().isIdentity()` (consistent with the other guards in `LowerColumnTransferReadToLoops`), or generalize the index update to follow `readOp.getPermutationMap()` across all memref dimensions.

</details>
