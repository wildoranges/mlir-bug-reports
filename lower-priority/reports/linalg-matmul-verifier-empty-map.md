> Draft, not filed. I do not plan to file it unless someone asks. F331.
> Lower because the input is not valid: it should be rejected, and the verifier crashes instead. Nothing was found that produces such an op.

# [fuzzer-found][mlir][linalg] The verifier of linalg.matmul asserts on an indexing map without results

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`matmul.mlir`:
```mlir
func.func @matmul(%a: tensor<f32>, %b: tensor<5x7xf32>, %out: tensor<3x7xf32>) -> tensor<3x7xf32> {
  %0 = linalg.matmul
      indexing_maps = [affine_map<(d0, d1, d2) -> ()>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>]
      ins(%a, %b : tensor<f32>, tensor<5x7xf32>) outs(%out : tensor<3x7xf32>) -> tensor<3x7xf32>
  return %0 : tensor<3x7xf32>
}
```

Command:
```console
$ mlir-opt matmul.mlir
```

No pass is needed. The input follows `@invalid_bcast_a` of `mlir/test/Dialect/Linalg/invalid.mlir`, with a zero-dimensional operand in place of the one-dimensional one. I ran the command on the commit above.

## Expected behaviour

An error. With the map `(d0, d1, d2) -> (d0)` and `tensor<3xf32>` there is one:

```
error: 'linalg.matmul' op Invalid broadcast requested, should be (d2).
```

`linalg.batch_matmul` reports an error for a map without results as well.

## Actual behaviour

```
LinalgOps.cpp:4236: bool mlir::linalg::MatmulOp::isValidLhsRhsBroadcastMap(AffineMap): Assertion `bcastMap.getNumResults() == 1 && "Expected single result dim expr."' failed.
```

It does not matter which of the two inputs has the map.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `isValidLhsRhsBroadcastMap`, `Expected single result dim expr`, `linalg.matmul indexing_maps verifier crash`, `linalg.matmul broadcast zero-dimensional` on 2026-12-23; no report of this bug found.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

A map with fewer results than the default one counts as a broadcast, also if it has none:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Linalg/IR/LinalgOps.cpp#L3974-L3979

`isValidLhsRhsBroadcastMap` then asserts that there is exactly one result and reads it:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Linalg/IR/LinalgOps.cpp#L4235-L4240

**Possible fix direction:**

Return false if the map does not have exactly one result. As a local experiment I did that. The input is then rejected with the error above, and the upstream tests in `Dialect/{Arith,Linalg,LLVMIR,MemRef,OpenACC,SPIRV,Tensor,Tosa,Vector}`, `Conversion` and `Target` give the same results as before.

</details>
