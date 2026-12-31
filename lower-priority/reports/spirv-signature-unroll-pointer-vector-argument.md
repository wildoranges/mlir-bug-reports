> Draft, not filed. I do not plan to file it unless someone asks. F439.
> Lower because upstream has the pattern only in test passes, and nothing was found that brings vectors of LLVM pointers to this conversion. [PR #240370](https://github.com/llvm/llvm-project/pull/240370) fixed the same mistake for the arguments that are not unrolled.

# [fuzzer-found][mlir][spirv] FuncOpVectorUnroll asserts on an argument that is a vector of pointers (arith.constant with a null zero attribute)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`pointer-vector.mlir`:
```mlir
func.func @simple_vector_8(%arg0 : vector<8x!llvm.ptr>) -> vector<8x!llvm.ptr> {
  return %arg0 : vector<8x!llvm.ptr>
}
```

Command:
```console
$ mlir-opt pointer-vector.mlir --test-spirv-func-signature-conversion
```

This is `@simple_vector_8` of `mlir/test/Conversion/ConvertToSPIRV/func-signature-vector-unroll.mlir`. I only changed the element type from `i32` to `!llvm.ptr`. `--test-spirv-vector-unrolling` and `--test-convert-to-spirv` assert on it too.

## Expected behaviour

The argument is split into two `vector<4x!llvm.ptr>`, or the function is left as it is.

The pattern accepts vectors of pointers elsewhere. A result of type `vector<8x!llvm.ptr>` is split into two of type `vector<4x!llvm.ptr>`, and an argument of type `vector<4x!llvm.ptr>` stays as it is. The same test file has two functions whose arguments have no zero attribute either (`@dynamic_tensor_arg` and `@tensor_of_vector_arg`), with the comment that they "should not crash".

## Actual behaviour

```
Matchers.h:93: bool mlir::detail::constant_op_binder<mlir::Attribute>::match(Operation *) [AttrT = mlir::Attribute]: Assertion `succeeded(result) && "expected ConstantLike op to be foldable"' failed.
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `"FuncOpVectorUnroll"`, `"unrollVectorsInSignatures"`, `"expected ConstantLike op to be foldable" spirv`, `"test-spirv-vector-unrolling"` and `"getZeroAttr" vector pointer` on 2026-12-28; no report for arguments that are unrolled found.
- PR #240370 (merged 2026-11-09) replaced the `arith.constant` placeholders of the arguments that are not unrolled by `unrealized_conversion_cast`, because `getZeroAttr` can return null. It left the two constants for the arguments that are unrolled.
- #131770 and #132158 (both closed) report the same assertion for arguments that are not unrolled. #205060 (closed) is about `getZeroAttr` on a tensor of vectors.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

For an argument that needs unrolling, the pattern creates two `arith.constant` ops with `getZeroAttr`: the vector into which the pieces are inserted, and a placeholder for the new arguments.

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/Transforms/SPIRVConversion.cpp#L1148-L1155

`getZeroAttr` is documented to return a null attribute for element types that are not booleans, integers or floats. An `arith.constant` without a value does not fold, and the greedy driver asserts when it asks for the value.

**Possible fix direction (not tried):**

Start from `ub.poison` in both places: every piece is written afterwards. That changes the `arith.constant dense<0>` lines that `func-signature-vector-unroll.mlir` checks for. Or return failure before the new function is created when `getZeroAttr` returns null.

</details>
