> Draft, not filed. I do not plan to file it unless someone asks. F389.
> Lower because it needs the option `use-rank-reducing-slices`, which is off by default, and nothing was found that writes a `tensor.pad` with a plain source and an encoded result. I saw one upstream test with such an op (tiling), without a unit dimension. IREE uses these patterns only with the other strategy, so do not name IREE.

# [fuzzer-found][mlir][linalg] linalg-fold-unit-extent-dims{use-rank-reducing-slices} drops the encoding of the result of tensor.pad (invalid IR)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`pad.mlir`:
```mlir
#CSR = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>
func.func @drop_unit_pad_dynamic_dims(%arg0: tensor<1x?xf32>) -> tensor<1x?xf32, #CSR>
{
  %cst0 = arith.constant 0.0 : f32
  %0 = tensor.pad %arg0 low[0, 5] high[0, 6] {
    ^bb0(%arg1: index, %arg2: index):
      tensor.yield %cst0 : f32
  } : tensor<1x?xf32> to tensor<1x?xf32, #CSR>
  return %0 : tensor<1x?xf32, #CSR>
}
```

Command:
```console
$ mlir-opt pad.mlir --linalg-fold-unit-extent-dims=use-rank-reducing-slices
```

The input verifies. It is `@drop_unit_pad_dynamic_dims` of `mlir/test/Dialect/Linalg/drop-unit-extent-dims.mlir`; I added the encoding to the result and removed an unused constant. I ran the commands shown here and below on the commit above.

## Expected behaviour

The pattern does not match, as without the option. `mlir-opt pad.mlir --linalg-fold-unit-extent-dims` leaves the op alone:

```mlir
    %padded = tensor.pad %arg0 low[0, 5] high[0, 6] {
    ^bb0(%arg1: index, %arg2: index):
      tensor.yield %cst : f32
    } : tensor<1x?xf32> to tensor<1x?xf32, #sparse>
    return %padded : tensor<1x?xf32, #sparse>
```

For the tiling of a `tensor.pad` with a plain source and an encoded result, `@dynamic_2d_pad_tensor_with_encoding` in `mlir/test/Interfaces/TilingInterface/tile-pad-using-interface.mlir` checks that the encoding is kept.

## Actual behaviour

```
pad.mlir:9:3: error: type of return operand 0 ('tensor<1x?xf32>') doesn't match function result type ('tensor<1x?xf32, #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>>') in function @drop_unit_pad_dynamic_dims
  return %0 : tensor<1x?xf32, #CSR>
  ^
pad.mlir:9:3: note: see current operation: "func.return"(%7) : (tensor<1x?xf32>) -> ()
```

With `--verify-each=false` the pass succeeds. The `tensor.pad` is replaced by a `tensor.insert_slice` into a `tensor.empty` of type `tensor<1x?xf32>`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `DropPadUnitDims`, `linalg-fold-unit-extent-dims encoding`, `linalg-fold-unit-extent-dims tensor.pad`, `linalg-fold-unit-extent-dims use-rank-reducing-slices`, `tensor.pad encoding lost`, `mlir tensor encoding dropped` on 2026-12-25; no report of this bug found.
- PR #207241 made the canonicalizations of `tensor.pad` keep the encoding. It does not touch this pattern. In its discussion there are different opinions on whether a transformation may drop an encoding. This report is about something else: the IR after the pass is not valid.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`DropPadUnitDims` refuses a source with an encoding, but does not look at the result:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Linalg/Transforms/DropUnitDims.cpp#L632-L635

`expandValue` refuses a destination with an encoding, which is why the default strategy leaves the op alone. With slices the pattern creates a new destination from the sizes and the element type, so this check does not see the encoding:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Linalg/Transforms/DropUnitDims.cpp#L714-L739

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Linalg/Transforms/DropUnitDims.cpp#L254-L258

**Possible fix direction (hypothesis):**

Refuse a result type with an encoding at the beginning, next to the check of the source. I did not compile this.

</details>
