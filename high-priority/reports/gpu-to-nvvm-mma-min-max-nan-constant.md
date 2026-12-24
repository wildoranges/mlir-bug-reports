> **Draft note (delete before filing).** F357, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 1: the default `--gpu-lower-to-nvvm-pipeline` fails on a valid program, and upstream passes produce the input of the faulty lowering. The conversion test in the tree has the wrong constant in its CHECK lines, because nothing translates its output.
> Against it: PR #88393 had the fix in April 2024 and was closed by its author in February 2025 without a review; it is a clean error, not a wrong value; no real program was found. The build has no NVPTX target, so the pipeline could not be run to the end: the control with `arith.addf` stops at the missing target as well, and only the messages differ.
> F321 ([draft](../../lower-priority/reports/llvm-constant-verifier-scalar-float-vector-type.md)) is the verifier that lets the constant through. File this one first.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][gpu] convert-gpu-to-nvvm writes a scalar NaN constant with a vector type for f16 maxf/minf on MMA matrices (gpu-lower-to-nvvm-pipeline fails on a valid program)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`matmul-relu.mlir`, a 16x16 f16 matmul followed by a maximum with 0:
```mlir
#matvec = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>]
gpu.module @m {
  gpu.func @matmul_relu(%a: memref<16x16xf16>, %b: memref<16x16xf16>, %c: memref<16x16xf16>) kernel {
    %zero = arith.constant dense<0.0> : vector<16x16xf16>
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f16
    %A = vector.transfer_read %a[%c0, %c0], %pad {in_bounds = [true, true]} : memref<16x16xf16>, vector<16x16xf16>
    %B = vector.transfer_read %b[%c0, %c0], %pad {in_bounds = [true, true]} : memref<16x16xf16>, vector<16x16xf16>
    %C = vector.transfer_read %c[%c0, %c0], %pad {in_bounds = [true, true]} : memref<16x16xf16>, vector<16x16xf16>
    %D = vector.contract {indexing_maps = #matvec, iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %A, %B, %C : vector<16x16xf16>, vector<16x16xf16> into vector<16x16xf16>
    %E = arith.maximumf %D, %zero : vector<16x16xf16>
    vector.transfer_write %E, %c[%c0, %c0] {in_bounds = [true, true]} : vector<16x16xf16>, memref<16x16xf16>
    gpu.return
  }
}
```

Command:
```console
$ mlir-opt matmul-relu.mlir --convert-vector-to-gpu --canonicalize --gpu-lower-to-nvvm-pipeline=cubin-format=llvm
```

`max.mlir` shows the conversion alone:
```mlir
gpu.module @m {
  gpu.func @max(%a: !gpu.mma_matrix<16x16xf16, "COp">, %b: !gpu.mma_matrix<16x16xf16, "COp">) -> !gpu.mma_matrix<16x16xf16, "COp"> {
    %0 = gpu.subgroup_mma_elementwise maxf %a, %b : (!gpu.mma_matrix<16x16xf16, "COp">, !gpu.mma_matrix<16x16xf16, "COp">) -> !gpu.mma_matrix<16x16xf16, "COp">
    gpu.return %0 : !gpu.mma_matrix<16x16xf16, "COp">
  }
}
```

```console
$ mlir-opt max.mlir --convert-gpu-to-nvvm
```

`--convert-vector-to-gpu` turns the maximum into `gpu.subgroup_mma_elementwise maxf`. The order of the passes is that of the integration test `mlir/test/Integration/GPU/CUDA/TensorCore/wmma-matmul-f16-elementwise.mlir`, which does the same with `arith.subf` and `arith.negf`. I ran the commands on the commit above. That build has no NVPTX target.

## Expected behaviour

The kernel is translated to LLVM IR, as it is with `arith.addf` in place of `arith.maximumf`.

## Actual behaviour

```
error: FloatAttr does not match expected type of the constant
error: LLVM Translation failed for operation: llvm.mlir.constant
note: see current operation: %0 = "llvm.mlir.constant"() <{value = 0x7E00 : f16}> : () -> vector<2xf16>
error: Failed creating the llvm::Module.
```

My build, which has no NVPTX target, reports the missing target as well.

The second command succeeds and writes this constant four times:

```mlir
%6 = llvm.mlir.constant(0x7E00 : f16) : vector<2xf16>
```

`arith.minimumf` and `minf` give the same. f32 matrices are not affected, because their registers are scalars.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `createMinMaxF`, `FloatAttr does not match expected type of the constant`, `gpu.subgroup_mma_elementwise maxf`, `wmma f16 max nan constant`, `splat constant mma elementwise` on 2026-12-23; no open issue or PR about this bug found.
- PR #88393 (opened 2024-04-11, closed 2025-02-17, not merged) has the same fix, with a test; it had no review.
- PR #221288 (merged 2026-12-11) reworked the lowering of the elementwise ops and kept this constant.

## AI Declaration

This bug was found by an AI agent that read the code while it drafted reports of other bugs; my automated MLIR testing tool did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

An f16 matrix is held in registers of type `vector<2xf16>`. `createMinMaxF` picks a vector or a scalar type for the comparison, but always passes a scalar `FloatAttr` for the NaN, together with the type of the operands:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/GPUToNVVM/WmmaOpsToNvvm.cpp#L333-L350

The verifier of `llvm.mlir.constant` accepts that, so the error appears only at the translation. The test of the conversion, `wmma-ops-to-nvvm.mlir`, has the scalar constant in four CHECK lines (338, 346, 354 and 362).

**Possible fix direction:**

Write a splat for vector types, as in PR #88393. As a local experiment I did that. The translation then succeeds, and the first command stops only at the missing NVPTX target, like the control with `arith.addf`. Of the 2,699 upstream tests in `Conversion`, `Dialect`, `Target/LLVMIR`, `IR` and `Transforms`, only `wmma-ops-to-nvvm.mlir` changes, because of the four CHECK lines.

</details>
