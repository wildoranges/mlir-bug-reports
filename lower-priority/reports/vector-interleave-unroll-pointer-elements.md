> Draft, not filed. I do not plan to file it unless someone asks. F377.
> Lower because it needs `vector.interleave` or `vector.deinterleave` on a vector of pointers with two or more dimensions, and nothing was found that writes one: the upstream code that creates these ops works on numbers or creates one-dimensional ones, and a search of the sources and tests of IREE, torch-mlir, onnx-mlir and Triton found no vector of pointers with two or more dimensions.
> Only a build with assertions was run. The same assertion comes from `--convert-vector-to-llvm` of onnx-mlir and from `iree-convert-to-llvm` of IREE, which use these patterns.

# [fuzzer-found][mlir][vector] Unrolling vector.interleave and vector.deinterleave asserts on vectors of pointers (arith.constant without a value)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`interleave.mlir`:
```mlir
func.func @interleave_2d(%V: vector<4x4x!llvm.ptr>, %arg1: vector<4x4x!llvm.ptr>) -> vector<4x8x!llvm.ptr> {
  %0 = vector.interleave %V, %arg1 : vector<4x4x!llvm.ptr> -> vector<4x8x!llvm.ptr>
  return %0 : vector<4x8x!llvm.ptr>
}
```

`deinterleave.mlir`:
```mlir
func.func @deinterleave_2d(%v: vector<4x8x!llvm.ptr>) -> (vector<4x4x!llvm.ptr>, vector<4x4x!llvm.ptr>) {
  %0, %1 = vector.deinterleave %v : vector<4x8x!llvm.ptr> -> vector<4x4x!llvm.ptr>
  return %0, %1 : vector<4x4x!llvm.ptr>, vector<4x4x!llvm.ptr>
}
```

Commands:
```console
$ mlir-opt interleave.mlir --convert-vector-to-llvm
$ mlir-opt deinterleave.mlir --convert-vector-to-llvm
```

The functions are from `mlir/test/Dialect/Vector/vector-unroll-options.mlir`; I only changed the element type from `i32` to `!llvm.ptr`. I ran the commands on the commit above.

## Expected behaviour

The ops are lowered to one shuffle for each row of a result, as with `i32`. The same ops on one-dimensional vectors of pointers are lowered to `llvm.shufflevector`, and `vector.transpose` of a `vector<4x8x!llvm.ptr>` is lowered too.

## Actual behaviour

Both commands crash with the same assertion:

```
mlir/include/mlir/IR/Matchers.h:93: bool mlir::detail::constant_op_binder<mlir::Attribute>::match(Operation *) [AttrT = mlir::Attribute]: Assertion `succeeded(result) && "expected ConstantLike op to be foldable"' failed.
...
#14 mlir::Operation::fold(llvm::SmallVectorImpl<mlir::OpFoldResult>&) mlir/lib/IR/Operation.cpp:668:5
#17 (anonymous namespace)::GreedyPatternRewriteDriver::processWorklist() mlir/lib/Transforms/Utils/GreedyPatternRewriteDriver.cpp:880:11
#23 (anonymous namespace)::ConvertVectorToLLVMPass::runOnOperation() mlir/lib/Conversion/VectorToLLVM/ConvertVectorToLLVMPass.cpp:105:11
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `UnrollInterleaveOp`, `UnrollDeinterleaveOp`, `vector.interleave llvm.ptr`, `vector.interleave crash`, `vector.deinterleave crash`, `"expected ConstantLike op to be foldable"`, `getZeroAttr vector ptr` on 2026-12-25; no report of this bug found.
- The patterns were added in PR #80967 and PR #94237. PR #125613 (merged) replaced the zero vector by `ub.poison` in the lowering of `vector.shape_cast`, in the same way as suggested below.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

Both patterns start from a zero vector of the result type and insert the rows into it:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/LowerVectorInterleave.cpp#L64-L65

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/LowerVectorInterleave.cpp#L129-L130

For a vector, `Builder::getZeroAttr` first asks for a zero of the element type. There is none for `!llvm.ptr`, so it returns a null attribute for the vector too:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/IR/Builders.cpp#L333-L351

So the `arith.constant` has no value, and the assertion fails when the greedy driver folds an op that uses it. `!llvm.ptr` is a legal element type of vectors: it implements `VectorElementTypeInterface`, and `mlir/test/Dialect/Vector/ops.mlir` has a `vector<8x16x!llvm.ptr<1>>`.

**Possible fix direction:**

Start from `ub.poison` instead of zero: every row is overwritten. The CHECK lines that expect the zero constant have to change. I have not tried it.

</details>
