> Draft, not filed. I do not plan to file it unless someone asks. F278.
> Lower because nothing was found that produces such an input: the test it comes from only checks that the ops can be read and printed. The input is an unmodified upstream test, so of the three encoding bugs (this one, [F279](../../high-priority/reports/fuse-elementwise-expand-shape-changes-result-type.md) and [F280](remove-outs-dependency-empty-without-encoding.md)) it is the easiest to show; they have different causes. File them together and link them.

# [fuzzer-found][mlir][linalg] convert-elementwise-to-linalg creates an invalid linalg.generic when the result type has an encoding and no operand has the same type

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`extf.mlir`:
```mlir
func.func @test_extf_tensor_encoding(%arg0 : tensor<8x8xf32, "foo">) -> tensor<8x8xf64, "foo"> {
  %0 = arith.extf %arg0 : tensor<8x8xf32, "foo"> to tensor<8x8xf64, "foo">
  return %0 : tensor<8x8xf64, "foo">
}
```

Command:
```console
$ mlir-opt extf.mlir --convert-elementwise-to-linalg
```

This is `@test_extf_tensor_encoding` of `mlir/test/Dialect/Arith/ops.mlir`, unmodified. `@test_cmpi_tensor_encoding` of the same file fails in the same way. That file only checks parsing and printing; running the pass on it is my addition. I ran the command on the commit above.

## Expected behaviour

A `linalg.generic` whose init operand has the type of the result.

## Actual behaviour

```
extf.mlir:2:8: error: 'linalg.generic' op expected type of operand #1 ('tensor<8x8xf64>') to match type of corresponding result ('tensor<8x8xf64, "foo">')
```

With `--verify-each=false` the pass succeeds and leaves this IR behind:

```mlir
    %0 = "tensor.empty"() : () -> tensor<8x8xf64>
    %1 = "linalg.generic"(%arg0, %0) <{...}> ({...}) : (tensor<8x8xf32, "foo">, tensor<8x8xf64>) -> tensor<8x8xf64, "foo">
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `convert-elementwise-to-linalg encoding`, `getOrCreateOperandsMatchingResultTypes` on 2026-12-23; no report of this bug found.
- The same omission was fixed in other places: issue #62304 (`tosa-to-linalg` created `tensor.empty` without the encoding) and PR #173720 (`CollapseShapeOp::build`).
- In the discussion of PR #207241 there are different opinions on whether a transformation may drop an encoding. This report is about something else: the IR after the pass is not valid.
- #238030 (open) is another bug in the same function: it takes the dynamic sizes from a scalar operand.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

If an operand has the type of the result, it becomes the init operand. Otherwise `getOrCreateOperandsMatchingResultTypes` creates a `tensor.empty` from the shape and the element type, without the encoding:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Linalg/Transforms/ElementwiseToLinalg.cpp#L44-L82

Its comment requires `v.getType() == t` and argues that elementwise ops guarantee equal shapes. The encoding is not part of the shape. The casts of `arith` require that operand and result have the same encoding, so such IR is what the dialect asks for.

**Possible fix direction:**

Pass the encoding of the result type to `tensor.empty`. As a local experiment I did that. Both inputs then give valid IR, and the tests in `Dialect/{Arith,Linalg,SparseTensor,Tensor,Tosa,XeGPU}` and `Conversion` still pass.

</details>
