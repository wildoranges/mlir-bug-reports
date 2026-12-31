> **Draft note (delete before filing).** Draft, not filed. F607, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `canonicalize` (a widely used production pass) emits verifier-invalid `tosa.mul` IR on valid, ordinary TOSA IR derived from an upstream canonicalize test by changing the multiplier tensor size from 1 to 4.
> Important caveat before filing: PR #203941 originally included a check forbidding `RemoveBroadcastTileFromBinaryElementwise` from matching the `shift` operand of `tosa.mul`, and removed it during review because no real-world use case was found ("In hindsight I can't think of a real world use-case for this and the better approach is likely to make the type system for scalars more flexible... Therefore I've removed both the test and the check"). However, the test `@dont_canonicalize_tile_used_as_mul_shift` remained in the merged commit and only passes by coincidence of broadcast shape (`tensor<1xf32>` vs `tensor<?xi8>`). Upstream may still consider this low-value or won't-fix unless they want the check restored or the test fixed.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][Tosa] canonicalize removes a broadcast tosa.tile feeding the shift operand of tosa.mul, emitting invalid IR

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

Caveats up front:
- **Known from PR #203941 review:** An earlier revision of PR #203941 (merged 2026-07-09) explicitly checked that the `tosa.tile` did not feed the `shift` operand of `tosa.mul`. That check was removed during review because no real-world use case was found (the author wrote that a more flexible scalar type system would be preferable and stated that both the test and the check were removed). However, the regression test `@dont_canonicalize_tile_used_as_mul_shift` remained in `mlir/test/Dialect/Tosa/canonicalize.mlir` (lines 2361–2369) and passes only by coincidence because broadcasting `[1]` with `[?]` yields `[?]` rather than `[1]`.
- No producer was found that constructs a `tosa.mul` whose `shift` operand comes from a `tosa.tile` of a dynamic `tensor<?xi8>`.
- The input below is modified from `@dont_canonicalize_tile_used_as_mul_shift` in `mlir/test/Dialect/Tosa/canonicalize.mlir` (only changing `tensor<1xf32>` to `tensor<4xf32>`).
- The failure is a clean verifier error (exit 1), not a crash or silent wrong value.

`four.mlir`:
```mlir
func.func @dont_canonicalize_tile_used_as_mul_shift(%lhs: tensor<4xf32>, %rhs: tensor<4xf32>, %shift: tensor<?xi8>) -> tensor<4xf32> {
  %multiples = tosa.const_shape values(dense<[1]> : tensor<1xindex>) : () -> !tosa.shape<1>
  %shift_static = tosa.tile %shift, %multiples : (tensor<?xi8>, !tosa.shape<1>) -> tensor<1xi8>
  %mul = tosa.mul %lhs, %rhs, %shift_static : (tensor<4xf32>, tensor<4xf32>, tensor<1xi8>) -> tensor<4xf32>
  return %mul : tensor<4xf32>
}
```

Command:
```console
$ mlir-opt four.mlir --canonicalize
```

## Expected behaviour

`tosa.tile` should not be folded into the `shift` operand (operand #2) of `tosa.mul`, because `shift` does not participate in broadcasting and must have type `tensor<1xi8>`. Both `tosa.tile` and `tosa.mul` should remain intact, matching the expectation of `@dont_canonicalize_tile_used_as_mul_shift` in `mlir/test/Dialect/Tosa/canonicalize.mlir`.

## Actual behaviour

```
four.mlir:4:10: error: 'tosa.mul' op operand #2 must be tosa-conformant scalar tensor of 8-bit signless integer values, but got 'tensor<?xi8>'
  %mul = tosa.mul %lhs, %rhs, %shift_static : (tensor<4xf32>, tensor<4xf32>, tensor<1xi8>) -> tensor<4xf32>
         ^
four.mlir:4:10: note: see current operation: %0 = "tosa.mul"(%arg0, %arg1, %arg2) : (tensor<4xf32>, tensor<4xf32>, tensor<?xi8>) -> tensor<4xf32>
```

With `--verify-each=false`, `--canonicalize` exits 0 and emits the invalid `tosa.mul`:
```mlir
%0 = "tosa.mul"(%arg0, %arg1, %arg2) : (tensor<4xf32>, tensor<4xf32>, tensor<?xi8>) -> tensor<4xf32>
```

On the unmodified upstream test `@dont_canonicalize_tile_used_as_mul_shift` (with `tensor<1xf32>`), `--canonicalize` exits 0 and leaves both ops untouched—not because it recognizes operand #2 as `shift`, but because `getBroadcastedShape([1], [?])` returns `[?]`, which does not equal the output shape `[1]`. With `tensor<4xf32>`, `getBroadcastedShape([4], [?])` returns `[4]`, which matches the output shape `[4]`, so the pattern fires and replaces `shift` with `%shift : tensor<?xi8>`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `RemoveBroadcastTileFromBinaryElementwise`, `tosa.mul shift tile canonicalize`, `tosa.tile tosa.mul shift canonicalize`, and checked recent commits to `mlir/lib/Dialect/Tosa/IR/TosaCanonicalizations.cpp` on 2026-12-29; no open or closed issue found.
- Related PR: PR #203941 (merged 2026-07-09) introduced `RemoveBroadcastTileFromBinaryElementwise` and discussed this exact case during review.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`RemoveBroadcastTileFromBinaryElementwise::matchAndRewrite` explicitly allows `tosa::MulOp` (which has 3 operands) alongside 2-operand elementwise ops, without verifying that `tileOutput` is operand 0 (`lhs`) or operand 1 (`rhs`) rather than operand 2 (`shift`):

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Tosa/IR/TosaCanonicalizations.cpp#L2414-L2448

When `tileOutput` is `shift` (operand 2), `lhsOperand == tileOutput` is false, so `otherOperand` becomes `lhsOperand`. The broadcast check then computes `getBroadcastedShape(lhs.shape, shift_input.shape)` against `output.shape`. When `lhs` has shape `[4]` and `shift_input` has shape `[?]`, the broadcasted shape is `[4] == output.shape`, so the pattern clones `tosa.mul` with `tensor<?xi8>` as operand #2.

Meanwhile, the upstream test `@dont_canonicalize_tile_used_as_mul_shift` only avoids triggering this because its multipliers have shape `[1]`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/test/Dialect/Tosa/canonicalize.mlir#L2361-L2369

**Possible fix direction (not tried):**

Restore the check rejecting `isa<tosa::MulOp>(user)` when `tileOutput == cast<tosa::MulOp>(user).getShift()` (or equivalently require `tileOutput == lhsOperand || tileOutput == rhsOperand`), and update or supplement `@dont_canonicalize_tile_used_as_mul_shift` with a non-singleton multiplier shape such as `tensor<4xf32>`.

</details>
