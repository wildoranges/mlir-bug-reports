> **Draft note (delete before filing).** Draft, not filed. F596, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: a registered pass (`xegpu-blocking`) asserts on an unmodified upstream test function (`load_matrix` with a scalar result) and on a modified upstream test (`store_matrix` with a scalar payload and an `inst_data` layout). Caveats: only observed on an assertions-enabled build (by code inspection, without assertions `UnrollLoadMatrixOp` falls through to `failure()`, while `UnrollStoreMatrixOp` dereferences a null `VectorType`); no registered pipeline was shown to reach these assertions (`gpu-lower-to-xevm-pipeline` asserts earlier in `xegpu-propagate-layout`); scalar payloads are lane-level IR whereas `xegpu-blocking` targets subgroup-level IR, though no documented precondition forbids scalar ops; and for `store_matrix`, attaching `inst_data` to a scalar payload is self-contradictory and only motivates a clean match failure or verifier rejection.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][XeGPU] xegpu-blocking asserts on scalar xegpu.load_matrix and scalar xegpu.store_matrix with inst_data

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

Caveats up front:
- This was only run on an assertions-enabled build. By code inspection, without assertions `UnrollLoadMatrixOp` returns `failure()` on the next check (when there is no layout), whereas `UnrollStoreMatrixOp` calls `valueTy.getShape()` on a null `VectorType` (undefined behaviour).
- No registered pipeline was shown to reach this assertion: running `--pass-pipeline='builtin.module(gpu-lower-to-xevm-pipeline)'` on `load_scalar.mlir` hits an earlier `cast<VectorType>` assertion in `xegpu-propagate-layout`.
- Scalar `xegpu.load_matrix` / `xegpu.store_matrix` are lane-level forms, whereas `xegpu-blocking` operates at the subgroup level; however, neither the pass description nor the op documentation states that scalar matrix ops are disallowed as input to `xegpu-blocking`.
- In the second reproducer (`store_scalar.mlir`), the IR attaches a subgroup/workgroup `inst_data` layout to a scalar `f32` store. The verifier currently accepts it because it returns early for non-vector payloads without checking `layout`; no upstream pass was found that produces this combination, so the expectation there is a clean match failure (or verifier rejection) rather than an assertion.

`load_scalar.mlir` (first function `@load_store_matrix_plain` from `mlir/test/Conversion/XeGPUToXeVM/loadstore_matrix.mlir`, unmodified; the full unmodified section of that upstream test fails at the same assertion):
```mlir
gpu.module @test_kernel [#xevm.target<chip = "pvc">] {
  gpu.func @load_store_matrix_plain(%arg0: memref<4096xi8, 3>) -> f32 {
    %0 = xegpu.create_mem_desc %arg0 : memref<4096xi8, 3> -> !xegpu.mem_desc<32x32xf32>
    %tid_x = gpu.thread_id x
    %c0 = arith.constant 0 : index
    %1 = xegpu.load_matrix %0[%c0, %tid_x] : !xegpu.mem_desc<32x32xf32>, index, index -> f32
    xegpu.store_matrix %1, %0[%c0, %tid_x] : f32, !xegpu.mem_desc<32x32xf32>, index, index
    gpu.return %1 : f32
  }
}
```

`store_scalar.mlir` (adapted from `@unroll_store_matrix` in `mlir/test/Dialect/XeGPU/xegpu-blocking.mlir`, changing the stored data type from `vector<1x32xf32>` to `f32`):
```mlir
gpu.module @test_kernel {
  gpu.func @unroll_store_matrix(%arg0: f32, %arg1: memref<32768xi8, 3>) {
    %0 = xegpu.create_mem_desc %arg1 : memref<32768xi8, 3> -> !xegpu.mem_desc<64x128xf32>
    xegpu.store_matrix %arg0, %0[0, 0] <{layout = #xegpu.layout<inst_data = [1, 16]>}> : f32, !xegpu.mem_desc<64x128xf32>
    gpu.return
  }
}
```

Commands:
```console
$ mlir-opt load_scalar.mlir --pass-pipeline='builtin.module(gpu.module(xegpu-blocking))'
$ mlir-opt store_scalar.mlir --pass-pipeline='builtin.module(gpu.module(xegpu-blocking))'
```

## Expected behaviour

Both inputs verify cleanly on parse. Since `load_scalar.mlir` has no blocking layout (`getTargetShape` returns `std::nullopt`), `UnrollLoadMatrixOp` should leave the op untouched instead of asserting. For `store_scalar.mlir`, `UnrollStoreMatrixOp` should return `failure()` (or the op verifier should reject a layout attribute on scalar `xegpu.store_matrix` / `xegpu.load_matrix`) instead of asserting and dereferencing a null `VectorType`.

## Actual behaviour

For `load_scalar.mlir`:
```
XeGPUUnroll.cpp:662: virtual LogicalResult (anonymous namespace)::UnrollLoadMatrixOp::matchAndRewrite(xegpu::LoadMatrixOp, PatternRewriter &) const: Assertion `valueTy && "the value type must be vector type!"' failed.
```

The same assertion triggers with `--verify-each=false`, and when preceded by `xegpu-wg-to-sg-distribute` (`--pass-pipeline='builtin.module(gpu.module(xegpu-wg-to-sg-distribute,xegpu-blocking))'`). Running the upstream test's own pass (`--convert-xegpu-to-xevm`) exits 0, and the vector-valued control `@unroll_load_matrix` from `mlir/test/Dialect/XeGPU/xegpu-blocking.mlir` exits 0.

For `store_scalar.mlir`:
```
XeGPUUnroll.cpp:708: virtual LogicalResult (anonymous namespace)::UnrollStoreMatrixOp::matchAndRewrite(xegpu::StoreMatrixOp, PatternRewriter &) const: Assertion `valueTy && "the value type must be vector type!"' failed.
```

The vector-valued control `@unroll_store_matrix` from `mlir/test/Dialect/XeGPU/xegpu-blocking.mlir` exits 0.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `UnrollLoadMatrixOp`, `UnrollStoreMatrixOp`, `"the value type must be vector type"`, `load_matrix xegpu-blocking`, `store_matrix xegpu-blocking`, and checked recent commits to `mlir/lib/Dialect/XeGPU/Transforms/XeGPUUnroll.cpp` on 2026-12-29; no report of this bug found.
- Background: `UnrollLoadMatrixOp` and `UnrollStoreMatrixOp` were introduced in PR #154637, and both assertions were added in PR #162780 (relanded in PR #163858).

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`UnrollLoadMatrixOp::matchAndRewrite` casts `op.getType()` to `VectorType` and asserts before calling `getTargetShape(op)`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/Transforms/XeGPUUnroll.cpp#L661-L666

`UnrollStoreMatrixOp::matchAndRewrite` calls `getTargetShape(op)` first, so a scalar store without a layout returns `failure()`. When a layout with `inst_data` is present, `getTargetShape(op)` succeeds (the `mem_desc` shape differs from `inst_data`), and execution reaches the assertion and then dereferences `valueTy.getShape()`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/Transforms/XeGPUUnroll.cpp#L702-L710

The verifier accepts scalar `load_matrix` and `store_matrix` ops whenever `subgroup_block_io` is absent, returning before checking `layout`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/IR/XeGPUOps.cpp#L125-L135

**Possible fix direction (not tried):**

Return `failure()` in both `UnrollLoadMatrixOp::matchAndRewrite` and `UnrollStoreMatrixOp::matchAndRewrite` when `valueTy` is null (and check `getTargetShape(op)` before or alongside that check). Optionally, tighten `IsValidMatrixOpParams` in `XeGPUOps.cpp` if `layout` is intended to be forbidden on scalar `load_matrix` / `store_matrix`.

</details>
