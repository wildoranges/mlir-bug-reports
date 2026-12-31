# Bugs in projects built on MLIR

18 entries, F286–F289, F326, F327, F497, F499, F512, F602, F603, F604, F622, F623, F624, F625, F628, F652: 16 in IREE and 2 in torch-mlir. Two were fixed by someone else before a draft was written; 13 have drafts here, and 3 are held or already tracked upstream.
**Nothing here is filed**; when one is, its number goes in the last column. Each draft names the version it was checked on, and the source files were also compared with
`main` on 2026-12-22 or 23; for F497, F499, F512 (2026-12-28) and F602, F603, F604, F622, F623, F624, F625, F628, F652 (2026-12-29) the commits to those files and upstream issues/PRs were checked on 2026-12-29.

The drafts were written with AI. IREE asks everyone who files an issue to understand the problem and to have checked every part that AI wrote (its AI tool
policy), so each draft is read and re-run before it is filed.

| F-ID | Draft | Goes to | As | Why | Filed |
|---|---|---|---|---|---|
| F289 | [torch-mlir/scalar-float-comparisons-nan.md](torch-mlir/scalar-float-comparisons-nan.md) | torch-mlir | issue | silently wrong result of `NonMaxSuppression` for boxes with zero area, without a NaN in the input; three CHECK lines have the present predicates |  |
| F326 | [iree/issue-22717-comment.md](iree/issue-22717-comment.md) | iree #22717 (and a [comment](../upstream-comments/242196.md) on llvm-project PR #242196) | comment | cause of an open issue: a plain f16 matmul does not compile for the default Vulkan target; the llvm-project pull request converts its i8 case, but not the f16 one |  |
| F288 | [iree/flow-canonicalization-unranked-tensor.md](iree/flow-canonicalization-unranked-tensor.md) | iree | issue | assertion; unranked tensors are hardly supported |  |
| F287 | [iree/demote-types-drop-scalable-dims.md](iree/demote-types-drop-scalable-dims.md) | iree | issue | a normal compilation does not get there |  |
| F497 | [iree/iree-vm-conversion-index-ops-rfft2d.md](iree/iree-vm-conversion-index-ops-rfft2d.md) | iree | issue | IREE does not convert the index dialect ops that tosa-to-linalg writes for tosa.rfft2d: iree-vm-conversion asserts when the height or width is dynamic, and static sizes do not compile for Vulkan, CUDA and ROCm; high priority |  |
| F499 | [iree/vectorize-memref-copy-zero-dim-sigfpe.md](iree/vectorize-memref-copy-zero-dim-sigfpe.md) | iree | issue | iree-codegen-vectorize-memref-copy divides by zero (SIGFPE) on a memref.copy with a zero-sized dimension; lower priority |  |
| F512 | [iree/vectorize-memref-copy-non-int-float-element.md](iree/vectorize-memref-copy-non-int-float-element.md) | iree | issue | iree-codegen-vectorize-memref-copy asserts on memref.copy with index or complex element types; lower priority |  |
| F602 | [iree/spirv-initial-vector-lowering-scalar-contract.md](iree/spirv-initial-vector-lowering-scalar-contract.md) | iree | issue | iree-spirv-initial-vector-lowering asserts on vector.contract with a scalar or 0-D vector result; mid priority |  |
| F603 | [iree/spirv-initial-vector-lowering-0d-reduction.md](iree/spirv-initial-vector-lowering-0d-reduction.md) | iree | issue | iree-spirv-initial-vector-lowering asserts rank == 1 on 0-D vector.reduction; lower priority |  |
| F623 | [iree/combine-layout-transformation-pack-bound-overflow.md](iree/combine-layout-transformation-pack-bound-overflow.md) | iree | issue | Compiling dynamic linalg.pack to CUDA or ROCm asserts in CombineLayoutTransformation (Too many bits for int64_t); high priority |  |
| F624 | [iree/llvmgpu-dynamic-attention-sigfpe.md](iree/llvmgpu-dynamic-attention-sigfpe.md) | iree | issue | Compiling dynamic attention to CUDA or ROCm crashes with SIGFPE in setAttentionReductionConfig instead of emitting a diagnostic; mid priority |  |
| F628 | [iree/drop-scatter-unit-index-depth-empty-batch.md](iree/drop-scatter-unit-index-depth-empty-batch.md) | iree | issue | DropScatterUnitIndexDepth asserts on iree_linalg_ext.scatter with no batch dimensions and unit index depth; mid priority |  |
| F652 | [iree/flow-resolve-shaped-dim-oob-index.md](iree/flow-resolve-shaped-dim-oob-index.md) | iree | issue | ResolveShapedDim asserts on a ranked tensor.dim with an out-of-bounds constant index instead of leaving it unchanged; lower priority |  |

## Held or already tracked upstream, without a draft

| F-ID | Project | Bug | Status |
|---|---|---|---|
| F604 | iree | iree-spirv-initial-vector-lowering unrolls vector-element memref transfer ops into invalid IR | Held until 2027-01-10: upstream LLVM RFC (discourse 93177) proposes rejecting vector.transfer_read/write on memrefs/tensors of vectors in the verifier, which would make this input invalid. No real compile reaches it and the failure is a clean verifier error. |
| F622 | torch-mlir | convert-torch-to-linalg divides by zero (SIGFPE) on empty aten.view | Already fixed in open approved llvm/torch-mlir PR #4776 (waiting for maintainer merge; explicitly guards zero products in calculateSingleDynamicSize and statically empty views before getMultiplier). Do not file a separate issue. |
| F625 | iree | IREE CUDA compilation asserts in setRootDefaultConfig when casting iree_codegen.ukernel.generic to PartitionableLoopsInterface | Reported upstream as iree-org/iree#19662 (open since 2025-01-10) with the exact same sample (ukernel_example.mlir), options, and assertion at KernelConfig.cpp:1853; a maintainer noted they no longer care much about this sample and may remove it. Still reproduces on IREE d7527a5cff72; do not file. |

## Fixed before a draft was written

Both are bugs of IREE that someone else fixed. There is nothing to file.

| F-ID | Bug | Fixed by | How it was checked |
|---|---|---|---|
| F286 | With --iree-opt-data-tiling, a matmul with dynamic shapes fails to compile (an empty padding loop becomes affine.delinearize_index with basis 0) | iree-org/iree PR #25367, merged 2026-12-14 | The patch was applied to `d7527a5cff72` on 2026-12-22 and both programs compiled; without it they still fail. iree-org/iree #25118, the report of someone else, is still open and could be told. |
| F327 | IREE keeps a linalg.matmul with an empty reduction dimension, and iree-flow-annotate-dispatches then asserts | iree-org/iree PR #25473, merged 2026-12-16 | The nightly 3.15.0rc20261216, just before the merge, crashes; 3.16.0rc20261217 and 3.16.0rc20261223 compile the program. The assertion is still there when the pass is run alone. |
