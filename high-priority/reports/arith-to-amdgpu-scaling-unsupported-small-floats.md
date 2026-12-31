> **Draft note (delete before filing).** Draft, not filed. F396, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 1: `iree-compile` fails for gfx950 on two valid programs with `f16` that it compiles for gfx942. Against it: I wrote these programs after an IREE test, and no real program was found that scales data of type `f16` or of a 6-bit type. IREE does not compile the 6-bit variant for gfx942 either, for another reason. Without condition 1 it would be on the mid-priority list, where F028 is, another bug in these two patterns.
> The open PR #221386 changes the same two patterns; look at it again before filing.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][ArithToAMDGPU] convert-arith-to-amdgpu rewrites arith.scaling_extf and arith.scaling_truncf for small float types that the amdgpu ops do not take (invalid IR; iree-compile crashes for gfx950)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux
- IREE runs: `d7527a5cff72` (assertions on); its bundled llvm-project has the same code in both patterns

## Reproducer

`truncf-f6.mlir` is `@scaling_truncf_vector_f16_to_f6E3M2FN` of `mlir/test/Dialect/Arith/expand-ops.mlir`, unmodified:
```mlir
func.func @scaling_truncf_vector_f16_to_f6E3M2FN(%arg0 : vector<4xf16>, %arg1: vector<4xf8E8M0FNU>) -> vector<4xf6E3M2FN> {
    %0 = arith.scaling_truncf %arg0, %arg1 : vector<4xf16>, vector<4xf8E8M0FNU> to vector<4xf6E3M2FN>
    return %0 : vector<4xf6E3M2FN>
}
```

`extf-f6.mlir` is `@conversion_scalar` of `mlir/test/Conversion/ArithToAMDGPU/scaling-extf.mlir`; I only changed `f8E5M2` to `f6E2M3FN`:
```mlir
func.func @conversion_scalar(%in: f6E2M3FN, %scale: f8E8M0FNU) -> f32 {
    %ext = arith.scaling_extf %in, %scale : f6E2M3FN, f8E8M0FNU to f32
    return %ext : f32
}
```

`iree-extf-f16.mlir`, written after `tests/e2e/linalg/fp4_f32_conversion.mlir` of IREE:
```mlir
func.func @f16_scaled_to_f32(%input: tensor<4xf16>, %scale: tensor<4xf8E8M0FNU>) -> tensor<4xf32> {
  %init0 = tensor.empty() : tensor<4xf32>
  %res = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]}
    ins(%input, %scale : tensor<4xf16>, tensor<4xf8E8M0FNU>) outs(%init0 : tensor<4xf32>) {
  ^bb0(%in: f16, %s: f8E8M0FNU, %out: f32):
    %2 = arith.scaling_extf %in, %s : f16, f8E8M0FNU to f32
    linalg.yield %2 : f32
  } -> tensor<4xf32>
  return %res : tensor<4xf32>
}
```

Commands:
```console
$ mlir-opt truncf-f6.mlir --convert-arith-to-amdgpu=arch=amdgpu9.50-amd-amdhsa
$ mlir-opt extf-f6.mlir --convert-arith-to-amdgpu=arch=amdgpu9.50-amd-amdhsa
$ iree-compile iree-extf-f16.mlir --iree-hal-target-backends=rocm --iree-rocm-target=gfx950 -o /dev/null
```

## Expected behaviour

The patterns leave ops with these types alone, as they do for ranked tensors and scalable vectors, so that `--arith-expand` or a later fallback can lower them. `mlir-opt --arith-expand` lowers the first two inputs, and `iree-compile` compiles the third for `gfx942`, where it does not use these patterns.

The input is valid: the two `arith` ops require matching shapes of data and scale and a strict change in width. Their descriptions refer to the OCP MXFP spec but give no list of allowed narrow types, and the pass does not say that other types must be expanded first.

## Actual behaviour

The first two commands: the pass succeeds, and the verifier refuses what it wrote.
```
truncf-f6.mlir:2:10: error: 'amdgpu.packed_scaled_trunc' op result #0 must be fixed-length vector of f8E5M2 type or f8E4M3FN type values of length 4 or fixed-length vector of f4E2M1FN type values of length 8, but got 'vector<5xf6E3M2FN>'
```
```
extf-f6.mlir:2:12: error: 'amdgpu.scaled_ext_packed' op operand #0 must be vector of f8E5M2 type or f8E4M3FN type values of length 1/2/3/4 or vector of f4E2M1FN type values of length 1/2/3/4/5/6/7/8, but got 'vector<1xf6E2M3FN>'
```

`iree-compile` crashes in `iree-convert-to-rocdl`, the pass that applies these patterns. The op reaches it as `arith.scaling_extf` from `vector<1xf16>` to `vector<1xf32>`, and the crash is in the conversion of the resulting `amdgpu.scaled_ext_packed`:
```
invalid element type for scaled ext
UNREACHABLE executed at mlir/lib/Conversion/AMDGPUToROCDL/AMDGPUToROCDL.cpp:2894!
```

With `iree-truncf-f16.mlir`, the same program with `arith.scaling_truncf` from `f32` to `f16`, `iree-compile` prints the first error above for `vector<2xf16>`. It also compiles for `gfx942`.

I tried both ops, scalar and `vector<4x...>`, with `f32` on the wide side, an `f8E8M0FNU` scale and all 15 builtin float types that are narrower than `f32`. `f4E2M1FN`, `f8E5M2` and `f8E4M3FN` work. `f6E2M3FN`, `f6E3M2FN`, `f8E4M3`, `f8E3M4`, `f8E5M2FNUZ`, `f8E4M3FNUZ`, `f8E4M3B11FNUZ`, `f8E8M0FNU`, `f8E5M3FNU`, `f16`, `bf16` and `tf32` give invalid IR.

The type on the wide side is not checked either. These two functions give invalid IR with the same command (`operand #0 must be vector of 32-bit float or 16-bit float or bfloat16 type values of length 1/2, but got 'vector<1xf64>'`, and `result #0 ... but got 'vector<2xf64>'`). With `f32` instead of `f64` both work, and so does `--arith-expand` before the pass.
```mlir
func.func @truncf_f64(%in: vector<4xf64>, %scale: vector<4xf8E8M0FNU>) -> vector<4xf8E5M2> {
  %0 = arith.scaling_truncf %in, %scale : vector<4xf64>, vector<4xf8E8M0FNU> to vector<4xf8E5M2>
  return %0 : vector<4xf8E5M2>
}
func.func @extf_f64(%in: vector<4xf8E5M2>, %scale: vector<4xf8E8M0FNU>) -> vector<4xf64> {
  %0 = arith.scaling_extf %in, %scale : vector<4xf8E5M2>, vector<4xf8E8M0FNU> to vector<4xf64>
  return %0 : vector<4xf64>
}
```

`linalg.scaled_contract` uses `arith.scaling_extf` in its region when the scales are `f8E8M0FNU` and the data is of a float type narrower than that of the accumulator. `@scaled_contract_as_loops` of `mlir/test/Dialect/Linalg/loops.mlir` with `f6E2M3FN` instead of `f8E5M2` fails in the same way with `--convert-arith-to-amdgpu=arch=amdgpu9.50-amd-amdhsa`, with or without `--convert-linalg-to-loops` before it.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ScalingExtFRewritePattern`, `ScalingTruncFRewritePattern`, `convert-arith-to-amdgpu scaling_extf`, `"amdgpu.scaled_ext_packed" operand must be`, `"packed_scaled_trunc" mlir`, `ArithToAMDGPU f6E2M3FN`, `"scaling_truncf" "f6E3M2FN" amdgpu`, `"invalid element type for scaled ext"`, `"ArithToAMDGPU" "scaling_extf"`, and `iree-org/iree` for `"invalid element type for scaled ext"` and `"scaling_extf" "gfx950" f6`, on 2026-12-25; no report of this bug found.
- Other changes in these two patterns: #252334 (scales that go through `vector.shape_cast`), PR #252592 (0-D vectors), PR #221386 (only `f8E8M0FNU` scales). None of them looks at the type of the data. PR #207327 made both patterns return failure for ranked tensors.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

Both patterns return failure for scalable vectors and ranked tensors, but do not look at the float types on either side:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/ArithToAMDGPU/ArithToAMDGPU.cpp#L441-L488

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/ArithToAMDGPU/ArithToAMDGPU.cpp#L564-L613

`amdgpu.scaled_ext_packed` and `amdgpu.packed_scaled_trunc` take only `f8E5M2`, `f8E4M3FN` and `f4E2M1FN` on the narrow side, and only `f32`, `f16` and `bf16` on the wide side:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/include/mlir/Dialect/AMDGPU/IR/AMDGPUOps.td#L185-L196

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/include/mlir/Dialect/AMDGPU/IR/AMDGPUOps.td#L244-L254

The patterns for `arith.extf` and `arith.truncf` in the same file have such a check (`isSupportedF8`):

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/ArithToAMDGPU/ArithToAMDGPU.cpp#L123-L124

**Possible fix direction:**

Return failure at the start of both patterns when the narrow type is none of the first three, or the wide type none of `f32`, `f16` and `bf16`. I have not tried it.

</details>
