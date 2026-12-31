> Draft, not filed. I do not plan to file it unless someone asks. F386.
> Lower because upstream has the pattern only in a test pass, and nothing was found that writes such a cast in a program. IREE runs the pattern in its SPIR-V pipeline; its pass asserts on these inputs too.
> [F385](../../mid-priority/reports/strided-slice-rewrites-unsigned-elements.md) (mid priority) is the same kind of assertion in the rewrites of `vector.extract_strided_slice`. Those are in `convert-vector-to-llvm` and need a change of their own. [F399](break-down-vector-bitcast-never-ends.md) is another bug in this pattern.

# [fuzzer-found][mlir][vector] BreakDownVectorBitCast asserts on a vector.bitcast to unsigned or signed integer elements

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`bitcast.mlir`:
```mlir
func.func @bitcast_i8_to_i32(%input: vector<16xi8>) -> vector<4xui32> {
  %0 = vector.bitcast %input : vector<16xi8> to vector<4xui32>
  return %0: vector<4xui32>
}
```

Command:
```console
$ mlir-opt bitcast.mlir --test-vector-break-down-bitcast
```

This is `@bitcast_i8_to_i32` of `mlir/test/Dialect/Vector/vector-break-down-bitcast.mlir`. I only changed the result type from `vector<4xi32>` to `vector<4xui32>`. I ran the command on the commit above.

An unmodified upstream test gives the same assertion with this pass, which it does not run itself:

```console
$ mlir-opt mlir/test/Integration/Dialect/Vector/CPU/print-int.mlir --pass-pipeline="builtin.module(func.func(test-vector-break-down-bitcast))"
```

## Expected behaviour

The cast is split, as it is for `i32`, or the pattern does not match, as for the other casts that it does not support (scalable vectors, a rank other than 1, a result with more elements).

## Actual behaviour

```
VectorTransforms.cpp:975: virtual LogicalResult (anonymous namespace)::BreakDownVectorBitCast::matchAndRewrite(vector::BitCastOp, PatternRewriter &) const: Assertion `elemType.isSignlessIntOrIndexOrFloat()' failed.
```

The IREE pass that uses this pattern asserts on both inputs, too (checked with IREE `d7527a5cff72`):

```console
$ iree-opt bitcast.mlir --pass-pipeline="builtin.module(func.func(iree-spirv-breakdown-large-vector))"
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `BreakDownVectorBitCast`, `vector.bitcast unsigned crash`, `vector.bitcast ui4`, `test-vector-break-down-bitcast` on 2026-12-25; no report of this bug found.
- PR #206683 (open) adds a check of the element counts to this pattern. It does not touch the assertion.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The pattern inserts the converted parts into a vector that it creates from a zero constant of the result element type. `arith.constant` accepts only signless integers, and the assertion guards it:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/VectorTransforms.cpp#L973-L979

**Possible fix direction (not tried):**

Return failure for these element types. Or start from `ub.poison` instead of the zero constant, because every element is written afterwards; that changes the output that `vector-break-down-bitcast.mlir` checks for.

</details>
