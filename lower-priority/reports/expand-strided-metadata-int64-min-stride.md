> Draft, not filed. I do not plan to file it unless someone asks.

# [fuzzer-found][mlir][memref] expand-strided-metadata folds a constant stride of INT64_MIN into a static entry that means "dynamic" (invalid memref.reinterpret_cast)

## LLVM version and environment

- Commit: `4c1d8c919dca9542fa703245445f8c8523a44d61` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

**About the input:** the stride is `INT64_MIN`, the value of `ShapedType::kDynamic`. The description of the strided layout (`BuiltinAttributes.td`) says that strides must be positive, also dynamic ones at run time, so this input may be undefined behaviour. The memref dialect accepts negative strides elsewhere (`@subview_negative_stride` in `mlir/test/Conversion/MemRefToLLVM/expand-then-convert-to-llvm.mlir` runs this pass on a stride of -1). I report it because the pass succeeds and leaves IR that its own verifier rejects.

`repro.mlir` is what `--canonicalize` writes from the upstream test `@subview_wrapped_stride` (`mlir/test/Dialect/MemRef/canonicalize.mlir`) when the offset is 0 instead of the wrapped value:
```mlir
module {
  func.func @subview_wrapped_stride(%arg0: memref<8xf32, strided<[1]>>) -> memref<?xf32, strided<[?]>> {
    %c-9223372036854775808 = arith.constant -9223372036854775808 : index
    %subview = memref.subview %arg0[0] [1] [%c-9223372036854775808] : memref<8xf32, strided<[1]>> to memref<1xf32, strided<[?]>>
    %cast = memref.cast %subview : memref<1xf32, strided<[?]>> to memref<?xf32, strided<[?]>>
    return %cast : memref<?xf32, strided<[?]>>
  }
}
```

Commands:
```console
$ mlir-opt repro.mlir -o /dev/null && echo verifies
$ mlir-opt repro.mlir --expand-strided-metadata
```

I ran these commands on the commit above.

## Expected behaviour

The value stays a dynamic operand, as the canonicalization test says since PR #223609: it "must remain a dynamic operand instead of being folded into a static entry".

## Actual behaviour

```console
$ mlir-opt repro.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt repro.mlir --expand-strided-metadata
repro.mlir:4:16: error: expected the number of 'strides' to match the number of dynamic entries in 'static_strides' (0 vs 1)
    %subview = memref.subview %arg0[0] [1] [%c-9223372036854775808] : memref<8xf32, strided<[1]>> to memref<1xf32, strided<[?]>>
               ^
repro.mlir:4:16: note: see current operation: %1 = "memref.reinterpret_cast"(%0#0) <{operandSegmentSizes = array<i32: 1, 0, 0, 0>, static_offsets = array<i64: 0>, static_sizes = array<i64: 1>, static_strides = array<i64: -9223372036854775808>}> : (memref<f32>) -> memref<1xf32, strided<[?]>>
```

With `--verify-each=false`, the pass exits 0 and prints this op.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `expand-strided-metadata kDynamic`, `SubviewFolder`, `dispatchIndexOpFoldResults kDynamic` on 2026-12-22; no report of this bug found.
- Same collision in canonicalizations: #223336 (fixed by PR #223609), #236727 (open), PR #254680 (merged 2026-12-24). They do not change this pass.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`SubviewFolder` builds the `memref.reinterpret_cast` from folded strides and offsets:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/MemRef/Transforms/ExpandStridedMetadata.cpp#L199-L202

The builder puts every constant into the static list, whatever its value:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/Utils/StaticValueUtils.cpp#L59-L65

**Possible fix direction (hypothesis):**

Materialize constants equal to `ShapedType::kDynamic` as `arith.constant` operands before building the op.

</details>
