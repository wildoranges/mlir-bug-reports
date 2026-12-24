> **Draft note (delete before filing).** F206, high priority. Not filed. Per [#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15) of the campaign thread, a batch of high-priority bugs is signed off in the thread before it is filed. Same TOSA dynamic-dim class as F190 (#254412) and F189.

# [fuzzer-found][mlir][tosa] tosa-to-linalg(-named): checkHasDynamicBatchDims adds a dynamic batch size for avg_pool2d and resize even when the result batch is static (invalid IR; iree-compile fails on valid programs)

## LLVM version and environment

- Commit: `9c9fd7bb3d833bb2d52531da7a324b8a7166ffac` (2026-12-19)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`repro.mlir`:
```mlir
func.func @avg_pool_dyn_batch(%arg0: tensor<?x4x4x1xf32>) -> tensor<1x2x2x1xf32> {
  %izp = "tosa.const"() <{values = dense<0.0> : tensor<1xf32>}> : () -> tensor<1xf32>
  %ozp = "tosa.const"() <{values = dense<0.0> : tensor<1xf32>}> : () -> tensor<1xf32>
  %0 = tosa.avg_pool2d %arg0, %izp, %ozp kernel([2, 2]) stride([2, 2]) pad([0, 0, 0, 0]) acc_type(f32)
       : (tensor<?x4x4x1xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x2x2x1xf32>
  return %0 : tensor<1x2x2x1xf32>
}
```

`repro2.mlir`:
```mlir
func.func @resize_dyn_batch(%arg0: tensor<?x2x2x1xf32>) -> tensor<1x4x4x1xf32> {
  %scale = tosa.const_shape values(dense<[4, 2, 4, 2]> : tensor<4xindex>) : () -> !tosa.shape<4>
  %offset = tosa.const_shape values(dense<[-1, -1]> : tensor<2xindex>) : () -> !tosa.shape<2>
  %border = tosa.const_shape values(dense<[1, 1]> : tensor<2xindex>) : () -> !tosa.shape<2>
  %0 = tosa.resize %arg0, %scale, %offset, %border mode<NEAREST_NEIGHBOR>
       : (tensor<?x2x2x1xf32>, !tosa.shape<4>, !tosa.shape<2>, !tosa.shape<2>) -> tensor<1x4x4x1xf32>
  return %0 : tensor<1x4x4x1xf32>
}
```

Commands:
```console
$ mlir-opt repro.mlir -o /dev/null && echo verifies
$ mlir-opt repro.mlir --pass-pipeline='builtin.module(func.func(tosa-to-linalg-named))'
$ mlir-opt repro2.mlir --pass-pipeline='builtin.module(func.func(tosa-to-linalg))'
$ mlir-opt repro.mlir --tosa-to-linalg-pipeline=validation=false
```

Both inputs verify (the batch is dynamic in the input and static in the result). I ran these commands on the commit above.

**How such input arises (IREE end-to-end compilation failure).** Valid TOSA programs where a constant input tensor is relaxed with a `tensor.cast` to a dynamic batch (runtime batch size is still 1) pass IREE's own TOSA validation (IREE attaches a TOSA target with `extensions = {"dynamic", "doubleround"}` and `level = none` before `tosa-validate`) and then fail `iree-compile` in `TosaToLinalgNamed` (`avg_pool2d`) and `TosaToLinalg` (`resize`):

`avg_pool.mlir`:
```mlir
func.func @avg_pool() {
  %0 = arith.constant dense<1.0> : tensor<1x4x4x1xf32>
  %c = tensor.cast %0 : tensor<1x4x4x1xf32> to tensor<?x4x4x1xf32>
  %izp = "tosa.const"() <{values = dense<0.0> : tensor<1xf32>}> : () -> tensor<1xf32>
  %ozp = "tosa.const"() <{values = dense<0.0> : tensor<1xf32>}> : () -> tensor<1xf32>
  %1 = tosa.avg_pool2d %c, %izp, %ozp kernel([2, 2]) stride([2, 2]) pad([0, 0, 0, 0]) acc_type(f32) : (tensor<?x4x4x1xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x2x2x1xf32>
  check.expect_eq_const(%1, dense<1.0> : tensor<1x2x2x1xf32>) : tensor<1x2x2x1xf32>
  return
}
```

`resize.mlir`:
```mlir
func.func @resize_nn() {
  %0 = arith.constant dense<1.0> : tensor<1x2x2x1xf32>
  %c = tensor.cast %0 : tensor<1x2x2x1xf32> to tensor<?x2x2x1xf32>
  %scale = tosa.const_shape values(dense<[4, 2, 4, 2]> : tensor<4xindex>) : () -> !tosa.shape<4>
  %offset = tosa.const_shape values(dense<[-1, -1]> : tensor<2xindex>) : () -> !tosa.shape<2>
  %border = tosa.const_shape values(dense<[1, 1]> : tensor<2xindex>) : () -> !tosa.shape<2>
  %1 = tosa.resize %c, %scale, %offset, %border mode<NEAREST_NEIGHBOR> : (tensor<?x2x2x1xf32>, !tosa.shape<4>, !tosa.shape<2>, !tosa.shape<2>) -> tensor<1x4x4x1xf32>
  check.expect_eq_const(%1, dense<1.0> : tensor<1x4x4x1xf32>) : tensor<1x4x4x1xf32>
  return
}
```

```console
$ iree-compile --output-format=vm-bytecode --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=generic avg_pool.mlir -o pool.vmfb
avg_pool.mlir:6:8: error: 'tensor.empty' op incorrect number of dynamic sizes, has 1, expected 0
  %1 = tosa.avg_pool2d %c, %izp, %ozp kernel([2, 2]) stride([2, 2]) pad([0, 0, 0, 0]) acc_type(f32) : (tensor<?x4x4x1xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x2x2x1xf32>
       ^
avg_pool.mlir:6:8: note: see current operation: %7 = "tensor.empty"(%5) : (index) -> tensor<1x2x2x1xf32>
$ iree-compile --output-format=vm-bytecode --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=generic resize.mlir -o resize.vmfb
resize.mlir:7:8: error: 'tensor.empty' op incorrect number of dynamic sizes, has 1, expected 0
  %1 = tosa.resize %c, %scale, %offset, %border mode<NEAREST_NEIGHBOR> : (tensor<?x2x2x1xf32>, !tosa.shape<4>, !tosa.shape<2>, !tosa.shape<2>) -> tensor<1x4x4x1xf32>
       ^
resize.mlir:7:8: note: see current operation: %8 = "tensor.empty"(%7) : (index) -> tensor<1x4x4x1xf32>
```

Both were run on 2026-12-19 with IREE `d7527a5cff72` (assertions on; bundled llvm-project `d894eac409` has the same `checkHasDynamicBatchDims` and callers as the commit above). Both programs compile cleanly (`exit 0`) when the `tensor.cast` is removed. With `--mlir-print-ir-after-failure`, the failing passes are `TosaToLinalgNamed` (`avg_pool.mlir`) and `TosaToLinalg` (`resize.mlir`) inside IREE's input conversion.

## Expected behaviour

The `tensor.empty` created for the result should receive one dynamic size per dynamic dimension of the *result* type (none here), or the pattern should fail to match.

## Actual behaviour

Both lowerings pass a dynamic batch size to `tensor.empty` whose type is static, failing verification:

```console
$ mlir-opt repro.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt repro.mlir '--pass-pipeline=builtin.module(func.func(tosa-to-linalg-named))'
repro.mlir:4:8: error: 'tensor.empty' op incorrect number of dynamic sizes, has 1, expected 0
  %0 = tosa.avg_pool2d %arg0, %izp, %ozp kernel([2, 2]) stride([2, 2]) pad([0, 0, 0, 0]) acc_type(f32)
       ^
repro.mlir:4:8: note: see current operation: %5 = "tensor.empty"(%3) : (index) -> tensor<1x2x2x1xf32>
$ mlir-opt repro2.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt repro2.mlir '--pass-pipeline=builtin.module(func.func(tosa-to-linalg))'
repro2.mlir:5:8: error: 'tensor.empty' op incorrect number of dynamic sizes, has 1, expected 0
  %0 = tosa.resize %arg0, %scale, %offset, %border mode<NEAREST_NEIGHBOR>
       ^
repro2.mlir:5:8: note: see current operation: %5 = "tensor.empty"(%4) : (index) -> tensor<1x4x4x1xf32>
$ mlir-opt repro.mlir --tosa-to-linalg-pipeline=validation=false
repro.mlir:4:8: error: 'tensor.empty' op incorrect number of dynamic sizes, has 1, expected 0
  %0 = tosa.avg_pool2d %arg0, %izp, %ozp kernel([2, 2]) stride([2, 2]) pad([0, 0, 0, 0]) acc_type(f32)
       ^
repro.mlir:4:8: note: see current operation: %4 = "tensor.empty"(%2) : (index) -> tensor<1x2x2x1xf32>
```

With TOSA 1.1 validation enabled (`--pass-pipeline='builtin.module(tosa-attach-target{specification_version=1.1.draft profiles=pro_fp extensions=dynamic}, tosa-validate, func.func(tosa-to-linalg-named))'` for `repro.mlir`, and `tosa-to-linalg` for `repro2.mlir`), both inputs pass `tosa-validate` and fail with the same `tensor.empty` verifier error.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: Searched open and closed `llvm/llvm-project` issues and PRs for `checkHasDynamicBatchDims`, `tosa avg_pool2d dynamic batch`, `tosa resize dynamic batch` and `tosa.resize tensor.empty` on 2026-12-19; no duplicate found.
- Same class: #254412 (`tosa.gather`), F189 (`tosa.reverse`); PR #72724 and PR #73240 fixed the same mismatch for `tosa.matmul` and `tosa.conv2d`.

## AI Declaration

This testcase was generated by an automated MLIR testing tool that I am developing; some of its steps use AI. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The shared helper `checkHasDynamicBatchDims` returns a `tensor.dim` of the batch of `params[0]` (the input) whenever *any* of `params` (`{input, op.getOutput()}`) has a non-static shape, without checking whether the result's batch dimension is dynamic:

https://github.com/llvm/llvm-project/blob/9c9fd7bb3d833bb2d52531da7a324b8a7166ffac/mlir/include/mlir/Dialect/Tosa/Utils/ConversionUtils.h#L62-L88

Both callers then create `tensor.empty` with the result shape and those `dynamicDims`:

https://github.com/llvm/llvm-project/blob/9c9fd7bb3d833bb2d52531da7a324b8a7166ffac/mlir/lib/Conversion/TosaToLinalg/TosaToLinalgNamed.cpp#L1260-L1301

https://github.com/llvm/llvm-project/blob/9c9fd7bb3d833bb2d52531da7a324b8a7166ffac/mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp#L2349-L2364

**Possible fix direction (hypothesis):**

Only push the dynamic batch size in `checkHasDynamicBatchDims` (or in its callers) when the result type's batch dimension (`op.getOutput()` dim 0) is dynamic.

</details>
