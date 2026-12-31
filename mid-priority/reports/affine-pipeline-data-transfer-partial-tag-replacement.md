> **Draft note (delete before filing).** Draft, not filed. F606, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `affine-pipeline-data-transfer` is a registered pass and silently corrupts DMA synchronization on an unmodified upstream test (`@same_memref_source_and_tag`, added by PR #186282) in roughly half of runs, as well as on a non-degenerate variant with disjoint source/tag slices and non-zero transfer count.
> Against it: no production pipeline in llvm-project, IREE, torch-mlir, onnx-mlir, or Triton runs this pass (only Flang registers it in `InitFIR.h`); not executed (upstream has no lowering from `affine.dma_start` to LLVM); sharing one memref as both DMA source and tag is rare; in the unmodified upstream test the transfer count is 0 and the memref has only 1 element (so source and tag overlap on the same element); and the failure is non-deterministic because `replaceAllMemRefUsesWith` iterates a pointer-keyed `DenseSet`, so the command must be run multiple times.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][Affine] affine-pipeline-data-transfer non-deterministically leaves affine.dma_wait waiting on an unused tag after partial replacement failure

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

Caveats up front:
- This was verified by reading the emitted IR, not by execution (upstream has no lowering from `affine.dma_start` to LLVM).
- Sharing one `memref` as both DMA source and DMA tag is uncommon.
- In the unmodified upstream test below (`@same_memref_source_and_tag`), the transfer count is `0`, the loop runs 1 iteration, and `%alloc` has size `1` (so source and tag would refer to the same element if the count were non-zero). A non-degenerate variant transferring 8 elements from disjoint offsets of `memref<16xf32>` across 4 iterations exhibits the exact same failure (shown below).
- No production pipeline in llvm-project, IREE, torch-mlir, onnx-mlir, or Triton runs `affine-pipeline-data-transfer`.
- Because user iteration depends on pointer addresses in a `DenseSet`, the bug triggers in roughly half of runs; run the command multiple times.

`same-tag.mlir` is `@same_memref_source_and_tag` from `mlir/test/Dialect/Affine/pipeline-data-transfer.mlir` (unmodified, added by PR #186282):

```mlir
func.func @same_memref_source_and_tag(%arg0: index, %arg1: index) {
  %c0 = arith.constant 0 : index
  %alloc = memref.alloc() : memref<1xf32>
  %alloc_0 = memref.alloc() : memref<100x100xf32, 2>
  affine.for %arg2 = 0 to 1 {
    affine.dma_start %alloc[%arg0], %alloc_0[%arg0, %arg0], %alloc[%c0], %c0 : memref<1xf32>, memref<100x100xf32, 2>, memref<1xf32>
    affine.dma_wait %alloc[%c0], %c0 : memref<1xf32>
  }
  return
}
```

Command (run multiple times; with ASLR enabled, both outputs appear):
```console
$ for i in $(seq 40); do
    mlir-opt same-tag.mlir --affine-pipeline-data-transfer | grep 'affine\.dma_wait'
  done | sort | uniq -c
```

## Expected behaviour

The test's own comment in `mlir/test/Dialect/Affine/pipeline-data-transfer.mlir` states that when replacing tag uses fails, the pass should gracefully skip replacement. In particular, `affine.dma_start` and `affine.dma_wait` must continue to reference the same tag memref (`%alloc`), deterministically on every run.

## Actual behaviour

The pass always exits 0 with valid IR, but across 40 runs on the reported commit it produced two different outputs:

- **16 of 40 runs (tag untouched, consistent):**
```mlir
    affine.for %arg2 = 0 to 1 {
      %0 = affine.apply #map(%arg2)
      affine.dma_start %alloc[%arg0], %alloc_0[%arg2 mod 2, symbol(%arg0), symbol(%arg0)], %alloc[%c0], %c0 : memref<1xf32>, memref<2x100x100xf32, 2>, memref<1xf32>
      affine.dma_wait %alloc[%c0], %c0 : memref<1xf32>
    }
```

- **24 of 40 runs (broken synchronization — `dma_wait` waits on `%alloc_1`, which no `dma_start` uses):**
```mlir
#map = affine_map<(d0) -> (d0 mod 2)>
module {
  func.func @same_memref_source_and_tag(%arg0: index, %arg1: index) {
    %c0 = arith.constant 0 : index
    %alloc = memref.alloc() : memref<1xf32>
    %alloc_0 = memref.alloc() : memref<2x100x100xf32, 2>
    %alloc_1 = memref.alloc() : memref<2x1xf32>
    affine.for %arg2 = 0 to 1 {
      %0 = affine.apply #map(%arg2)
      affine.dma_start %alloc[%arg0], %alloc_0[%arg2 mod 2, symbol(%arg0), symbol(%arg0)], %alloc[%c0], %c0 : memref<1xf32>, memref<2x100x100xf32, 2>, memref<1xf32>
      affine.dma_wait %alloc_1[%arg2 mod 2, 0], %c0 : memref<2x1xf32>
    }
    memref.dealloc %alloc_0 : memref<2x100x100xf32, 2>
    return
  }
}
```

In the broken output, `affine.dma_start` still uses `%alloc[%c0]` as its tag, while `affine.dma_wait` waits on `%alloc_1[%arg2 mod 2, 0]`, a freshly allocated memref that no `affine.dma_start` ever writes to, and `%alloc_0` is immediately deallocated after the loop. The existing FileCheck test in `pipeline-data-transfer.mlir` only checks the function label and `affine.for`, so it passes on both outputs.

With address space randomization disabled (`setarch -R`), all 40 runs on this build produced the broken output (which output dominates under `setarch -R` depends on memory layout). On the control `@loop_step` from the same test file (where source and tag are distinct memrefs), all 40 runs produced identical valid output.

The bug does not depend on the degenerate 0-element count or 1-element memref. With a non-zero transfer size (8 elements), disjoint source and tag offsets in `memref<16xf32>`, and 4 iterations:

```mlir
func.func @same_memref_source_and_tag_nonzero(%arg0: index) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %alloc = memref.alloc() : memref<16xf32>
  %alloc_0 = memref.alloc() : memref<100x100xf32, 2>
  affine.for %arg2 = 0 to 4 {
    affine.dma_start %alloc[%arg0], %alloc_0[%arg0, %arg0], %alloc[%c8], %c8 : memref<16xf32>, memref<100x100xf32, 2>, memref<16xf32>
    affine.dma_wait %alloc[%c8], %c8 : memref<16xf32>
  }
  return
}
```

20 of 40 runs produced the same mismatched `affine.dma_wait %alloc_1[%arg1 mod 2, 8], %c8 : memref<2x16xf32>` while `affine.dma_start` kept `%alloc[%c8]`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `"affine-pipeline-data-transfer"`, `replaceAllMemRefUsesWith`, `"PipelineDataTransfer"`, `60021`, and checked commits to `mlir/lib/Dialect/Affine/Utils/Utils.cpp` and `PipelineDataTransfer.cpp` on 2026-12-29; no report of this bug found.
- This silent partial-replacement behavior was exposed by PR #186282 (which closed #60021 by replacing an `llvm_unreachable` on replacement failure with `return failure()` and adding `@same_memref_source_and_tag`).

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

1. `replaceAllMemRefUsesWith` collects the users of `oldMemRef` into an unordered pointer-keyed `DenseSet<Operation *>`, then mutates each user in iteration order and returns `failure()` on the first failure without rolling back earlier replacements:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Affine/Utils/Utils.cpp#L1330-L1374

2. The single-op overload rejects any dereferencing op that uses `oldMemRef` more than once (`affine.dma_start` uses `%alloc` as both source and tag), while succeeding on `affine.dma_wait`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Affine/Utils/Utils.cpp#L1157-L1162

3. Therefore, whenever `DenseSet` iteration visits `affine.dma_wait` before `affine.dma_start`, `dma_wait` is rewritten to `%alloc_1` before `dma_start` fails. `doubleBuffer` in `PipelineDataTransfer.cpp` catches the failure, erases only `ivModTwoOp`, leaves the rewritten `dma_wait` (and unused `%alloc_1`) behind, and returns `false` without signaling failure or restoring `dma_wait`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Affine/Transforms/PipelineDataTransfer.cpp#L110-L126

**Possible fix direction (not tried):**

Validate that every collected user in `opsToReplace` can be replaced (including checking for multiple dereferencing uses in one op) *before* mutating any operation — or roll back previous replacements on failure — and use a deterministic container (`SetVector<Operation *>`) instead of `DenseSet<Operation *>`. Note that switching to `SetVector` alone without pre-checking or rollback would only make the output deterministic (and could deterministically pick the broken order). Also erase `newMemRef` in `doubleBuffer` when `replaceAllMemRefUsesWith` fails.

</details>
