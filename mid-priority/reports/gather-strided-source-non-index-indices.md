> **Draft note (delete before filing).** F291, mid priority. Not filed. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `xegpu-vector-linearize` is part of `--gpu-lower-to-xevm-pipeline`, and three passes of IREE use the pattern, but nothing was found that hands them a gather with a strided subview and `i32` indices. The sparsifier with 32-bit indices comes close (`--sparsification-and-bufferization="vl=8 enable-simd-index32"` on a sparse matrix times a column of a dense matrix): it writes such a gather, but with a `memref.cast` to a dynamic layout in between, and then the pattern does not match.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][vector] RemoveStrideFromGatherSource asserts when the indices of vector.gather are not of index type

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`gather.mlir`:
```mlir
func.func @strided_gather(%base: memref<100x3xf32>, %idxs: vector<4xi32>, %mask: vector<4xi1>, %pass_thru: vector<4xf32>) -> vector<4xf32> {
  %c0 = arith.constant 0 : index
  %column = memref.subview %base[0, 0] [100, 1] [1, 1] : memref<100x3xf32> to memref<100xf32, strided<[3]>>
  %res = vector.gather %column[%c0] [%idxs], %mask, %pass_thru : memref<100xf32, strided<[3]>>, vector<4xi32>, vector<4xi1>, vector<4xf32> into vector<4xf32>
  return %res : vector<4xf32>
}
```

Command:
```console
$ mlir-opt gather.mlir --xegpu-vector-linearize
```

It follows `@strided_gather` of `mlir/test/Dialect/Vector/vector-gather-lowering.mlir`, with `vector<4xi32>` in place of `vector<4xindex>`. I ran the commands shown here and below on the commit above.

## Expected behaviour

The gather is lowered, as it is with `vector<4xindex>`. The op accepts indices of any integer type, and the first example in its description uses `i32`.

## Actual behaviour

```
Matchers.h:93: bool mlir::detail::constant_op_binder<mlir::Attribute>::match(Operation *) [AttrT = mlir::Attribute]: Assertion `succeeded(result) && "expected ConstantLike op to be foldable"' failed.
```

`--test-vector-gather-lowering` fails in the same way.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `RemoveStrideFromGatherSource`, `vector.gather strided index type i32`, `expected ConstantLike op to be foldable gather`, `vector.gather i32 indices crash` on 2026-12-23; no report of this bug found.
- #205977 (open) and its fix PR #216492 (open) are the same oversight in `convert-vector-to-xegpu`, in another file.
- PR #189178 (open) changes `Gather1DToConditionalLoads` in the same file and does not touch this pattern. PR #195359 (merged) fixed the offset of the subview in it.
- #187215 (open) asks what `vector.gather` on a strided memref means.

## AI Declaration

This bug was found by reading the code, at a place that an AI step of my automated MLIR testing tool had pointed to; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The pattern builds the constant for the stride as an `index` attribute, whatever the type of the indices is:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/LowerVectorGather.cpp#L163-L168

For `vector<4xi32>`, `DenseElementsAttr::get` returns a null attribute. The `arith.constant` without a value is created, and folding it asserts.

**Possible fix direction:**

Cast the indices to `index` first, as `Gather1DToConditionalLoads` does. As a local experiment I did that. The input is then lowered, and the tests in `Dialect/{Vector,XeGPU,GPU}` and `Conversion/{VectorToLLVM,VectorToXeGPU,VectorToSCF}` still pass.

</details>
