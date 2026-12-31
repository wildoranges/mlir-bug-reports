> **Draft note (delete before filing).** Draft, not filed. F613, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: shared transform code in `VectorTransforms.cpp` (`combineContractAndBroadcast`) emits verifier-invalid `vector.shape_cast` on valid masked `vector.contract` IR, and reproduces identically in IREE production passes (`iree-codegen-generic-vectorization`, `iree-llvmgpu-tensorcore-vectorization`, `iree-llvmcpu-mmt4d-vector-lowering`).
> Caveats: upstream only exposes this pattern via a test pass (`--test-vector-reduction-to-contract-patterns`) and transform dialect ops; the doc comment on `combineContractAndBroadcast` (`VectorTransforms.cpp:297-300`) explicitly says non-leading unit dimensions are unsupported, while lines 438–444 mistakenly assume preceding checks enforced that precondition; no real program producing this exact masked broadcast+contract was found; and the symptom is a clean verifier error.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][Vector] combineContractAndBroadcast always drops leading mask dimensions, emitting invalid vector.shape_cast when a dropped unit reduction dimension is not leading

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux
- IREE run: `d7527a5cff72` (assertions on)

## Reproducer

Caveats up front:
- **Documented limitation vs. missing guard:** The comment above `combineContractAndBroadcast` (`mlir/lib/Dialect/Vector/Transforms/VectorTransforms.cpp:297-300`) states: *"For masked vector.contract, the mask requires updating when a dimension is dropped. In such cases, the dropped dimensions must correspond to the mask's leading unit dimensions. Supporting more generic cases (e.g. non-unit dims) is not supported."* However, the implementation at lines 438–444 asserts in a comment that *"These conditions are effectively verified in the blocks preceeding this one"*, when in fact the preceding code only verifies that dropped dimensions have size 1 and never checks that they are leading. As a result, instead of returning `failure()` when a dropped unit dimension is not leading, the pattern rewrites the op into verifier-invalid IR.
- Upstream MLIR only exposes `populateVectorReductionToContractPatterns` via `--test-vector-reduction-to-contract-patterns` and two transform dialect ops, not in a registered upstream pass; downstream, IREE runs these patterns in registered production passes including `iree-codegen-generic-vectorization`, `iree-llvmgpu-tensorcore-vectorization`, and `iree-llvmcpu-mmt4d-vector-lowering`.
- No real end-to-end program was found that produces a masked `vector.contract` with broadcasts on both operands and a non-leading unit reduction dimension.
- The failure is a clean verifier error (exit 1), not a crash or silent miscompilation.
- The reproducer is modified from `@contract_broadcast_unit_dim_reduction_masked` in `mlir/test/Dialect/Vector/vector-reduce-to-contract.mlir` by swapping iteration dimensions 0 and 1 consistently across the indexing maps, `iterator_types`, and mask type (`vector<1x8x8x4xi1>` -> `vector<8x1x8x4xi1>`), representing the same contraction.

`unit-second.mlir`:
```mlir
#map0 = affine_map<(d0, d1, d2, d3) -> (d1, d0, d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d1, d2, d3)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d0, d2)>
func.func @contract_broadcast_unit_dim_reduction_masked(%arg0 : vector<8x4xi32>, %arg1 : vector<8x4xi32>, %arg2 : vector<8x8xi32>, %mask: vector<8x1x8x4xi1>) -> vector<8x8xi32> {
    %0 = vector.broadcast %arg0 : vector<8x4xi32> to vector<1x8x4xi32>
    %1 = vector.broadcast %arg1 : vector<8x4xi32> to vector<1x8x4xi32>
    %result = vector.mask %mask {
      vector.contract {
        indexing_maps = [#map0, #map1, #map2],
        iterator_types = ["parallel", "reduction", "parallel", "reduction"],
        kind = #vector.kind<add>
      } %0, %1, %arg2 : vector<1x8x4xi32>, vector<1x8x4xi32> into vector<8x8xi32>
    } : vector<8x1x8x4xi1> -> vector<8x8xi32>
    return %result : vector<8x8xi32>
}
```

Commands:
```console
$ mlir-opt unit-second.mlir --test-vector-reduction-to-contract-patterns
$ iree-opt unit-second.mlir --pass-pipeline='builtin.module(func.func(iree-codegen-generic-vectorization))'
```

## Expected behaviour

`vector.contract` does not restrict the ordering of iteration dimensions, and its mask dimensions follow the order of `iterator_types`. Either `combineContractAndBroadcast` should drop the mask dimension(s) indicated by `unusedDimsBitVector` (producing `vector<8x8x4xi1>`), or it should return `failure()` when any dropped dimension is not a leading dimension of the mask.

## Actual behaviour

With `mlir-opt`:
```
unit-second.mlir:8:7: error: 'vector.shape_cast' op has different number of elements at source (256) and result (32)
      vector.contract {
      ^
unit-second.mlir:8:7: note: see current operation: %0 = "vector.shape_cast"(%arg3) : (vector<8x1x8x4xi1>) -> vector<1x8x4xi1>
```

With `--verify-each=false`, `mlir-opt` exits 0 and leaves the invalid `vector.shape_cast` (dropping dim 0 of size 8 instead of dim 1 of size 1) feeding `vector.mask`:
```mlir
%0 = "vector.shape_cast"(%arg3) : (vector<8x1x8x4xi1>) -> vector<1x8x4xi1>
%1 = "vector.mask"(%0) ({
  %2 = "vector.contract"(%arg0, %arg1, %arg2) ... : (vector<8x4xi32>, vector<8x4xi32>, vector<8x8xi32>) -> vector<8x8xi32>
  "vector.yield"(%2) : (vector<8x8xi32>) -> ()
}) : (vector<1x8x4xi1>) -> vector<8x8xi32>
```

IREE's `iree-codegen-generic-vectorization`, `iree-llvmgpu-tensorcore-vectorization`, and `iree-llvmcpu-mmt4d-vector-lowering` (checked with `iree-opt` of IREE `d7527a5cff72`) produce the exact same verifier error on `unit-second.mlir`. The unmodified upstream control `@contract_broadcast_unit_dim_reduction_masked` (where the dropped unit reduction dimension is leading, mask `vector<1x8x8x4xi1>`) exits 0 on both `mlir-opt` and `iree-opt`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `combineContractAndBroadcast mask`, `CombineContractBroadcast unit dim mask`, `populateVectorReductionToContractPatterns mask`, and checked recent commits to `mlir/lib/Dialect/Vector/Transforms/VectorTransforms.cpp` on 2026-12-29; no report of this bug found.
- Related PRs:
  - PR #140050 (merged 2025-05-27) added the masked `vector.contract` handling in `combineContractAndBroadcast`.
  - PR #243445 (opened 2026-11-17, still open as of 2026-12-29) generalizes a different contraction pattern (`castAwayContractionLeadingOneDim`) to drop non-leading unit parallel dimensions and remove the corresponding dimension from the mask.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The doc comment states that dropped dimensions must be leading unit dimensions:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/VectorTransforms.cpp#L297-L300

When updating the mask, `combineContractAndBroadcast` assumes the unused dimensions are the leading `unusedDimsBitVector.count()` dimensions and calls `.drop_front(unusedDimsBitVector.count())` without checking which bit positions in `unusedDimsBitVector` are set:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/VectorTransforms.cpp#L438-L454

When `unusedDimsBitVector` has bit 1 set (for `vector<8x1x8x4xi1>`), `count()` is 1, so `drop_front(1)` drops dim 0 (size 8) instead of dim 1 (size 1), creating a `vector.shape_cast` from `vector<8x1x8x4xi1>` (256 elements) to `vector<1x8x4xi1>` (32 elements).

**Possible fix direction (not tried):**

Build `newShape` and `newShapeScalableDims` by filtering out the exact indices set in `unusedDimsBitVector` (since every dropped dimension is already checked to have unit size, `vector.shape_cast` preserves the element count and drops the matching mask dimensions), or return `failure()` if any bit set in `unusedDimsBitVector` is not part of a leading prefix.

</details>
