> Draft, not filed. I do not plan to file it unless someone asks. F420.
> Lower because, upstream, only the test pass was seen to reach it with `index`. The IREE pass `iree-spirv-initial-vector-lowering` asserts on the input, too, but a sum of `index` values did not get through `iree-compile`: index types must not cross the dispatch boundary there.

# [fuzzer-found][mlir][vector] Unrolling vector.multi_reduction asserts if the result is a scalar of type index

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`index.mlir`:
```mlir
func.func @vector_multi_reduction_scalar(%v: vector<4x2xindex>, %acc: index) -> index {
  %0 = vector.multi_reduction #vector.kind<add>, %v, %acc [0, 1] : vector<4x2xindex> to index
  return %0 : index
}
```

Command:
```console
$ mlir-opt index.mlir --test-vector-unrolling-patterns
```

This is `@vector_multi_reduction_scalar` of `mlir/test/Dialect/Vector/vector-unroll-options.mlir`. I only changed the element type from `f32` to `index`. I ran the command on the commit above.

The Linalg vectorizer writes this op for a sum over a tensor of `index`:

```mlir
func.func @sum(%a: tensor<4x2xindex>, %acc: tensor<index>) -> tensor<index> {
  %0 = linalg.generic {indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> ()>], iterator_types = ["reduction", "reduction"]}
    ins(%a : tensor<4x2xindex>) outs(%acc : tensor<index>) {
  ^bb0(%x: index, %s: index):
    %r = arith.addi %s, %x : index
    linalg.yield %r : index
  } -> tensor<index>
  return %0 : tensor<index>
}
```

After `transform.structured.vectorize` it has `vector.multi_reduction <add>, %1, %4 [0, 1] : vector<4x2xindex> to index`, and the command above asserts on the output.

## Expected behaviour

The reduction is unrolled, as it is for `f32`: two reductions of `vector<2x2xindex>`, chained through the accumulator.

## Actual behaviour

```
Casting.h:561: decltype(auto) llvm::cast(const From &) [To = mlir::VectorType, From = mlir::Type]: Assertion `isa<To>(Val) && "cast<Ty>() argument of incompatible type!"' failed.
```

If the result is a vector, elements of type `index` are unrolled correctly: `vector<4x6xindex> to vector<4xindex>` gives the expected slices.

The IREE pass that uses this pattern asserts, too (checked with IREE `d7527a5cff72`):

```console
$ iree-opt index.mlir --pass-pipeline="builtin.module(func.func(iree-spirv-initial-vector-lowering))"
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `UnrollMultiReductionPattern`, `vector.multi_reduction unroll index`, `vector.multi_reduction unroll crash`, `vector.multi_reduction scalar result unroll`, `multi_reduction index isIntOrFloat`, `test-vector-unrolling-patterns crash` on 2026-12-28; no report of this bug found.
- #64075 (closed) was the same assertion for an `f32` result. PR #188633 (merged) added the branch for scalar results, with the check that excludes `index`.
- #231904 (open) is a crash of `UnrollContractionPattern` on a scalar result, which is another pattern.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The pattern recognizes a scalar result with `isIntOrFloat()`, which is false for `index`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/VectorUnroll.cpp#L606-L609

It then takes the branch for vector results and creates a `vector.extract_strided_slice` of the scalar accumulator:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/VectorUnroll.cpp#L660-L661

**Possible fix direction (not tried):**

Ask whether the result is a vector instead, or use `isIntOrIndexOrFloat()`. The branch for scalar results does not depend on the element type.

</details>
