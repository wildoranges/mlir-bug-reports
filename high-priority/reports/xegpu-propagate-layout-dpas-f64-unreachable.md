> Draft, not filed. F493, high priority.
> High: the documented vector conversion of the XeVM pipeline turns a valid `f64` matrix contraction into an `xegpu.dpas` on `f64`, and the layout propagation aborts on that op. Against it: PVC has no `f64` DPAS, so the right result for `f64` is a clean error, and the conversion has to be switched on with `enable-vector-to-xegpu=true`.
> `tf32`, which the target lists for A and B, aborts in the same helper. A separate reproducer shows a second `tf32` failure in `convert-xegpu-to-xevm` (F473); the pipeline was not tested with the layout fixed.

# [fuzzer-found][mlir][xegpu] xegpu-propagate-layout hits llvm_unreachable for xegpu.dpas on f64 (gpu-lower-to-xevm-pipeline aborts on an f64 matrix multiplication)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`matmul.mlir`:
```mlir
#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
module {
  gpu.module @kernels {
    gpu.func @matmul(%arg0: memref<8x8xf64>, %arg1: memref<8x16xf64>, %arg2: memref<8x16xf64>) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
      %c0 = arith.constant 0 : index
      %0 = ub.poison : f64
      %1 = vector.transfer_read %arg0[%c0, %c0], %0 {in_bounds = [true, true]} : memref<8x8xf64>, vector<8x8xf64>
      %2 = vector.transfer_read %arg1[%c0, %c0], %0 {in_bounds = [true, true]} : memref<8x16xf64>, vector<8x16xf64>
      %3 = vector.transfer_read %arg2[%c0, %c0], %0 {in_bounds = [true, true]} : memref<8x16xf64>, vector<8x16xf64>
      %4 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %1, %2, %3 : vector<8x8xf64>, vector<8x16xf64> into vector<8x16xf64>
      vector.transfer_write %4, %arg2[%c0, %c0] {in_bounds = [true, true]} : vector<8x16xf64>, memref<8x16xf64>
      gpu.return
    }
  }
}
```

Command:
```console
$ mlir-opt matmul.mlir --gpu-lower-to-xevm-pipeline="enable-vector-to-xegpu=true zebin-chip=pvc binary-format=skip"
```

This is what `transform.structured.vectorize_children_and_apply_patterns` makes of the matrix multiplication written as `linalg.generic` on `memref<8x8xf64>` and `memref<8x16xf64>`. In the pipeline, `convert-vector-to-xegpu` turns the `vector.contract` into an `xegpu.dpas` on `f64`.

## Expected behaviour

An error. For the same program on `f32`, which DPAS does not support either, the pipeline says `failed to legalize operation 'xegpu.dpas' that was explicitly marked illegal`.

## Actual behaviour

```
Invalid int or float
UNREACHABLE executed at mlir/include/mlir/Dialect/XeGPU/uArch/uArchBase.h:565!
...
#10 mlir::xegpu::uArch::SubgroupMatrixMultiplyAcc::getSupportedK(mlir::Type) const uArchBase.h:548:3
#12 getDpasInstDataLayouts(mlir::VectorType, mlir::VectorType, mlir::VectorType, mlir::xegpu::uArch::MMAInstructionInterface const*) XeGPULayoutImpl.cpp:1347:21
#15 mlir::xegpu::setupDpasLayout(mlir::xegpu::LayoutKind, mlir::VectorType, mlir::VectorType, mlir::VectorType, mlir::xegpu::DistributeLayoutAttr, int, mlir::xegpu::uArch::uArch const*) XeGPULayoutImpl.cpp:1786:8
```

It is the same with `xegpu-op-level=subgroup`. An `xegpu.dpas` on `i64` aborts `--xegpu-propagate-layout` in the same way.

So does one on `tf32`, although the target table lists `tf32` as a supported type for A and B. I tried it with the kernel of `mlir/test/Integration/Dialect/XeGPU/SG/simple_gemm.mlir`, with `tf32` instead of `f16` for A and B and with K = 8.

A multiplication on `f16`, with K = 16 instead of 8, goes through the whole pipeline with the same options. The comparison on `f32` above keeps K = 8.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the high-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/high-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `getSupportedK`, `"Invalid int or float"`, `xegpu dpas tf32 layout`, `setupDpasLayout getSupportedK unreachable`, `uArchBase.h UNREACHABLE xegpu-propagate-layout`, `xegpu-propagate-layout dpas unsupported element type`, `xegpu dpas f64` on 2026-12-28; no report of this bug found.
- #180107 (fixed by PR #185081, merged 2026-03-25) was an `llvm_unreachable` in `convert-xegpu-to-xevm` for unsupported element types of `xegpu.dpas`. The fix checks the types in that pass. The layout propagation runs before it.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observations:**

`getSupportedK` knows element types of 4, 8, 16 and 32 bits:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/XeGPU/uArch/uArchBase.h#L546-L568

`f64` and `i64` have 64 bits. MLIR reports a bit width of 19 for `tf32`, although XeGPU-to-XeVM counts one `tf32` operand per 32-bit word. The table of supported types just above lists it:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/XeGPU/uArch/uArchBase.h#L530-L533

The caller already handles an empty answer:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/Transforms/XeGPULayoutImpl.cpp#L1346-L1348

The same function for `xegpu.dpas_mx` returns an empty list in the default case, with the comment "Return empty so callers can gracefully reject unsupported types instead of aborting":

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/XeGPU/uArch/uArchBase.h#L620-L637

**Possible fix direction (not tried):**

Return an empty list here as well, and treat `tf32` as a type of 32 bits.

</details>
