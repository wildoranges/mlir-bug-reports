> **Draft note (delete before filing).** Draft, not filed. F053, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `--gpu-async-region` (and `--gpu-lower-to-xevm-pipeline`) emits verifier-invalid IR on a valid stream-based `gpu.launch_func` (also produced by `--gpu-kernel-outlining` from a stream-based `gpu.launch`). Borderline: the op description states that stream-based and dependency-based async models are mutually exclusive, so the right fix may be skipping stream-based launches or diagnosing them cleanly rather than supporting mixed models.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][gpu] gpu-async-region adds an async token to a stream-based gpu.launch_func, producing invalid IR

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

Direct `gpu.launch_func` reproducer (`stream-launch-func.mlir`):
```mlir
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @k() kernel {
      gpu.return
    }
  }
  func.func @f(%stream: !llvm.ptr) {
    %c1 = arith.constant 1 : index
    gpu.launch_func <%stream : !llvm.ptr> @kernels::@k blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1)
    return
  }
}
```

Command:
```console
$ mlir-opt stream-launch-func.mlir -o /dev/null
$ mlir-opt stream-launch-func.mlir --gpu-async-region
```

The same stream-based `gpu.launch_func` is produced by `--gpu-kernel-outlining` from a stream-based `gpu.launch` (`stream-launch.mlir`), and then fails inside `--gpu-lower-to-xevm-pipeline` (which runs `gpu-async-region`):
```mlir
func.func @f(%stream: !llvm.ptr) {
  %c1 = arith.constant 1 : index
  gpu.launch <%stream : !llvm.ptr> blocks(%bx, %by, %bz) in (%gx = %c1, %gy = %c1, %gz = %c1)
             threads(%tx, %ty, %tz) in (%txs = %c1, %tys = %c1, %tzs = %c1) {
    gpu.terminator
  }
  return
}
```

Command:
```console
$ mlir-opt stream-launch.mlir -o /dev/null
$ mlir-opt stream-launch.mlir --gpu-kernel-outlining --gpu-lower-to-xevm-pipeline
```

Caveat: the initial stream-based launch is hand-written, and running `--gpu-async-region` on stream-based launches sits on the boundary between two async models that the `gpu.launch_func` documentation declares mutually exclusive.

## Expected behaviour

`--gpu-async-region` does not produce verifier-invalid IR: it either skips `gpu.launch_func` operations that already use the stream-based async model (`asyncObject`) or reports a pass diagnostic explaining that stream-based launches cannot be converted to dependency-based async regions.

## Actual behaviour

Both inputs verify cleanly on their own (exit 0), but `--gpu-async-region` adds a `!gpu.async.token` dependency and result to the stream-based `gpu.launch_func`, failing verification:

```
stream-launch-func.mlir:9:5: error: 'gpu.launch_func' op stream-based and dependency-based async models are mutually exclusive
    gpu.launch_func <%stream : !llvm.ptr> @kernels::@k blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1)
    ^
stream-launch-func.mlir:9:5: note: see current operation: %2 = "gpu.launch_func"(%1, %0, %0, %0, %0, %0, %0, %arg0) <{kernel = @kernels::@k, operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1>}> : (!gpu.async.token, index, index, index, index, index, index, !llvm.ptr) -> !gpu.async.token
```

Through `--gpu-kernel-outlining --gpu-lower-to-xevm-pipeline`:

```
stream-launch.mlir:3:3: error: 'gpu.launch_func' op stream-based and dependency-based async models are mutually exclusive
  gpu.launch <%stream : !llvm.ptr> blocks(%bx, %by, %bz) in (%gx = %c1, %gy = %c1, %gz = %c1)
  ^
stream-launch.mlir:3:3: note: see current operation: %2 = "gpu.launch_func"(%1, %0, %0, %0, %0, %0, %0, %arg0) <{kernel = @f_kernel::@f_kernel, operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1>}> : (!gpu.async.token, index, index, index, index, index, index, !llvm.ptr) -> !gpu.async.token
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `"gpu-async-region" "mutually exclusive"`, `"rewriteAsyncOp" launch_func`, `"AsyncRegionRewriter" stream`, `gpu.launch_func "asyncObject"` on 2026-12-29; no report of this bug found.
- PR #213031 (merged 2026-07-30) added stream-based async mode to `gpu.launch`, preserved it in kernel outlining, and added the mutual-exclusion check in `verifyLaunchAsyncModel`.
- Open issue #195434 is a separate issue in `--gpu-to-llvm` ignoring `asyncObject` when async dependencies are present (filed before the verifier check).
- PR #90876 (merged 2024-05-02) touched `gpu-async-region` for `gpu.alloc host_shared`, not stream-based `gpu.launch_func`.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`ThreadTokenCallback::visit` treats every operation implementing `gpu::AsyncOpInterface` as eligible for dependency-based token threading, and `rewriteAsyncOp` adds an async dependency token and clones the operation with an extra `!gpu.async.token` result without checking whether a `gpu::LaunchFuncOp` already carries an `asyncObject`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/GPU/Transforms/AsyncRegionRewriter.cpp#L78-L127

`DeferWaitCallback` also adds async dependencies to any `gpu::AsyncOpInterface` operation without checking for `asyncObject`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/GPU/Transforms/AsyncRegionRewriter.cpp#L271-L277

Because `gpu::LaunchFuncOp` implements `gpu::AsyncOpInterface` even when using the stream-based model, the rewritten operation has both `asyncToken` and `asyncObject`, which `verifyLaunchAsyncModel` rejects:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/GPU/IR/GPUDialect.cpp#L686-L697

The pass is part of `--gpu-lower-to-xevm-pipeline`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/GPU/Pipelines/GPUToXeVMPipeline.cpp#L64

**Possible fix direction (not tried):**

In `ThreadTokenCallback::visit` and `DeferWaitCallback` (or via an `AsyncOpInterface` query), check whether a `gpu::LaunchFuncOp` has an `asyncObject` and either skip rewriting it (treating it like a side-effecting non-token op so host synchronization is inserted if needed) or emit an op error and signal pass failure cleanly.

</details>
