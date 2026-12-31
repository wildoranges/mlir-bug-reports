> Draft, not filed. I do not plan to file it unless someone asks. F380.
> Lower because of the sizes: the transposed dimensions have 2^63 elements (32 EiB), so only the compiler ever sees the type.
> `vector-element-count-overflow-asserts.md` reports the same assertion in verifiers.

# [fuzzer-found][mlir][vector] All four vector.transpose lowerings of --convert-vector-to-llvm assert on a 2 x 2^62 transpose (the element count overflows int64_t)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

**About the input:** the size is only written in the type, and it is unrealistically large (2^63 elements). The type and the op are accepted: `mlir-opt transpose.mlir` succeeds.

`transpose.mlir`:
```mlir
func.func @transpose23(%arg0: vector<2x4611686018427387904xf32>) -> vector<4611686018427387904x2xf32> {
  %0 = vector.transpose %arg0, [1, 0] : vector<2x4611686018427387904xf32> to vector<4611686018427387904x2xf32>
  return %0 : vector<4611686018427387904x2xf32>
}
```

Commands:
```console
$ mlir-opt transpose.mlir --convert-vector-to-llvm
$ mlir-opt transpose.mlir --convert-vector-to-llvm="vector-transpose-lowering=shuffle1d"
$ mlir-opt transpose.mlir --convert-vector-to-llvm="vector-transpose-lowering=shuffle16x16"
$ mlir-opt transpose.mlir --convert-vector-to-llvm="vector-transpose-lowering=llvmintr"
```

It is `@transpose23` of `mlir/test/Dialect/Vector/vector-transpose-lowering.mlir`; I only changed the 3 to 2^62. I ran the commands on the commit above.

## Expected behaviour

The pattern does not match, or an error is reported, but the compiler does not crash. For `tensor.collapse_shape` with the same shape, `mlir/test/Dialect/Tensor/invalid.mlir` expects the error `number of elements exceeds the int64 range`.

## Actual behaviour

All four commands assert. The first and the last one:

```
BuiltinTypeInterfaces.cpp:86: static int64_t mlir::ShapedType::getNumElements(ArrayRef<int64_t>): Assertion `num.has_value() && "integer overflow in element count computation"' failed.
```

The two with shuffles:

```
<unknown>:0: error: vector types must have positive constant sizes but got -9223372036854775808
StorageUniquerSupport.h:180: Assertion `succeeded( ConcreteT::verifyInvariants(getDefaultDiagnosticEmitFn(ctx), args...))' failed.
```

`force-32bit-vector-indices=false` changes nothing, for any of the four. A transpose that leaves the large dimension in place, from `vector<1x8x4611686018427387904xf32>` with the permutation `[1, 0, 2]`, does not crash, although that vector has more elements: `mlir-opt` exits with 0 and moves eight whole rows. I did not translate the result to LLVM IR.

Without assertions, `getNumElements` multiplies the signed sizes without a check. If the product wraps to −2^63, the loop of the first lowering does not run, and the op is replaced by `ub.poison`. I read this from the code; I did not run a build without assertions.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `TransposeOpLowering vector overflow`, `vector.transpose large crash`, `TransposeOp2DToShuffleLowering overflow`, `transposeToShuffle1D overflow` on 2026-12-25; no report of this bug found.
- The same assertion was fixed in other places: #178362 (PR #178395, which added `tryGetNumElements`), #221590 (PR #222117, `tensor.collapse_shape` and `tensor.expand_shape`) and PR #205245 (mem2reg for `memref.alloca`).

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The three patterns multiply the sizes without a check for overflow. `eltwise`, the default:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/LowerVectorTranspose.cpp#L346

`shuffle1d` and `shuffle16x16`:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/LowerVectorTranspose.cpp#L466

`llvmintr`:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/VectorToLLVM/ConvertVectorToLLVM.cpp#L2309-L2310

**Possible fix direction:**

I did not compile a fix. The patterns could call `ShapedType::tryGetNumElements` and return `notifyMatchFailure` if it has no value. Alternatively, `VectorType::verify` could reject types whose element count does not fit in `int64_t`.

</details>
