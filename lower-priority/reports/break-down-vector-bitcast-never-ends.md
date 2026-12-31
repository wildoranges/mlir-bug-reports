> Draft, not filed. I do not plan to file it unless someone asks. F399.
> Lower because upstream has the pattern only in a test pass, and no pipeline was found that brings such an op to it. Upstream passes do write `vector.bitcast` ops that keep the number of elements (`convert-xegpu-to-xevm`: 8 x i16 to 8 x f16). IREE runs the pattern in its SPIR-V pipeline; its pass does not end on this input either.

# [fuzzer-found][mlir][vector] BreakDownVectorBitCast never ends on a vector.bitcast that keeps the number of elements

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`bitcast.mlir`:
```mlir
func.func @bitcast_f32_to_i32_vector(%arg0: vector<16xf32>) -> vector<16xi32> {
  %0 = vector.bitcast %arg0 : vector<16xf32> to vector<16xi32>
  return %0 : vector<16xi32>
}
```

Command:
```console
$ timeout 10 mlir-opt bitcast.mlir --test-vector-break-down-bitcast
```

This is a function of `mlir/test/Conversion/VectorToLLVM/vector-to-llvm-interface.mlir`, unchanged; that test runs another pass. I ran the command on the commit above.

## Expected behaviour

The cast stays as it is: there is nothing to break down. The description of `vector.bitcast` has a cast to an element type of the same size among its examples.

## Actual behaviour

`mlir-opt` does not end; it is stopped after 10 seconds (exit code 124), and its memory keeps growing. With `-debug-only=greedy-rewriter` the log shows the same step again and again: a `vector.bitcast` is inserted, the one before it is erased, and the new one is taken from the worklist.

With 4 elements instead of 16 the control function of the test pass leaves the op alone, and the command ends.

The pass of IREE that uses this pattern does the same (checked with IREE `d7527a5cff72`):

```console
$ timeout 10 iree-opt bitcast.mlir --pass-pipeline="builtin.module(func.func(iree-spirv-breakdown-large-vector))"
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `BreakDownVectorBitCast`, `test-vector-break-down-bitcast`, `"vector.bitcast" hang`, `"vector.bitcast" "infinite loop"`, `vector.bitcast same element count pattern never terminates`, `greedy rewriter infinite vector.bitcast` on 2026-12-25; no report of this bug found.
- PR #206683 (open) makes the same pattern decline casts whose element counts do not divide each other. From reading its diff, equal counts still get through.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The comment says "Require casting to less elements", but the condition lets equal counts through:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/VectorTransforms.cpp#L961-L971

With equal counts the ratio is 1. The loop then runs once: it takes a slice of the whole vector and creates a `vector.bitcast` with the same types as the original:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/VectorTransforms.cpp#L985-L997

The control function of the test pass asks whether the last source dimension is larger than 4, and the one of IREE whether the source has more than 4 elements. Both are 16 after every rewrite, so they accept the new op too. By default the greedy driver has no limit on the rewrites within one iteration.

**Possible fix direction (not tried):**

Use `<=` in the condition, as the comment says.

</details>
