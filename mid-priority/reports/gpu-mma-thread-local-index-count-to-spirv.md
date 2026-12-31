> **Draft note (delete before filing).** Draft, not filed. F431, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `convert-gpu-to-spirv` and the SPIR-V pipeline of IREE use these patterns, and the output is clearly invalid. The condition that is missing is code that writes these ops with other than one index. The maintainers may prefer to require one index in the verifiers of the GPU ops; then the text `(or [0, 0])` in their descriptions has to change.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][gpu] convert-gpu-to-spirv emits an invalid spirv.CompositeExtract or CompositeInsert for gpu.subgroup_mma_extract_thread_local and gpu.subgroup_mma_insert_thread_local with two constant indices or with none

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`extract.mlir`:
```mlir
module attributes {
  gpu.container_module,
  spirv.target_env = #spirv.target_env<#spirv.vce<v1.6,
    [Shader, CooperativeMatrixKHR, Float16, Int8],
    [SPV_KHR_storage_buffer_storage_class, SPV_KHR_cooperative_matrix]>,
    #spirv.resource_limits<>>} {
  gpu.module @kernels {
    gpu.func @gpu_wmma_extract_thread_local_op(%m: !gpu.mma_matrix<16x16xf32, "AOp">,
                                  %ptr: memref<16x16xf32, #spirv.storage_class<StorageBuffer>>) kernel
      attributes {spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [32, 4, 1]>} {
      %c0 = arith.constant 0 : index
      %val = gpu.subgroup_mma_extract_thread_local %m[%c0, %c0] : !gpu.mma_matrix<16x16xf32, "AOp"> -> f32
      memref.store %val, %ptr[%c0, %c0] : memref<16x16xf32, #spirv.storage_class<StorageBuffer>>
      gpu.return
    }
  }
}
```

Command:
```console
$ mlir-opt extract.mlir --convert-gpu-to-spirv
```

This is `@gpu_wmma_extract_thread_local_op` of `mlir/test/Conversion/GPUToSPIRV/wmma-ops-to-spirv-khr-coop-matrix.mlir`. I only changed the indices from `[%c0]` to `[%c0, %c0]`. I ran the commands on the commit above.

## Expected behaviour

The pattern does not match, as for an index that is not a constant (`indices must be constants`), or it lowers the op to valid SPIR-V. The descriptions of both GPU ops name the form with two indices: "an index of 0 (or [0, 0])".

## Actual behaviour

The pass writes a `spirv.CompositeExtract` with two indices, which its verifier rejects:

```
extract.mlir:12:14: error: cannot extract from non-composite type 'f32' with index 0
      %val = gpu.subgroup_mma_extract_thread_local %m[%c0, %c0] : !gpu.mma_matrix<16x16xf32, "AOp"> -> f32
             ^
```

`gpu.subgroup_mma_insert_thread_local` fails in the same way (`@gpu_wmma_insert_thread_local_op` of the same file, an `f16` matrix), and so does an empty list of indices. The verifiers of the GPU ops accept an empty list, but the descriptions do not say what it means.

| Op | Indices | Error |
|---|---|---|
| `gpu.subgroup_mma_extract_thread_local` | `[]` | `expected at least one index for spirv.CompositeExtract` |
| `gpu.subgroup_mma_insert_thread_local` | `[%c0, %c0]` | `cannot extract from non-composite type 'f16' with index 0` |
| `gpu.subgroup_mma_insert_thread_local` | `[]` | `expected at least one index for spirv.CompositeExtract` |

With one index, both ops are converted correctly.

IREE uses the same patterns in `iree-convert-to-spirv`. With the op in a `func.func`, that pass gives the same error (checked with IREE `d7527a5cff72`).

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `subgroup_mma_extract_thread_local`, `subgroup_mma_insert_thread_local spirv`, `WmmaExtractOpToSPIRVLowering`, `"expected at least one index for spirv.CompositeExtract"`, `"cannot extract from non-composite type"`, `convert-gpu-to-spirv cooperative matrix extract index` on 2026-12-28; no report of this bug found.
- #254415 (fixed by PR #255386) is a crash in the folder of the `spirv.CompositeExtract` that this pattern writes for one index. It is another bug.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observations:**

Both patterns copy all constant indices of the GPU op into the `indices` attribute of the SPIR-V op. They do not check how many there are:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/GPUToSPIRV/WmmaOpsToSPIRV.cpp#L194-L206

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/GPUToSPIRV/WmmaOpsToSPIRV.cpp#L225-L236

The first index into a cooperative matrix already selects a scalar, so the check of the indices rejects a second one:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/IR/SPIRVOps.cpp#L226-L249

An empty list is rejected before that:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/IR/SPIRVOps.cpp#L251-L262

With `--verify-each=false` the pass succeeds and leaves the invalid op in the output.

**Possible fix direction (not tried):**

Return `notifyMatchFailure` in both patterns when `op.getIndices().size() != 1`.

</details>
