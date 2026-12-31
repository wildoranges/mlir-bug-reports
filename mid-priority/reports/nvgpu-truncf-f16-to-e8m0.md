> **Draft note (delete before filing).** Draft, not filed. F455, mid priority. Not filed. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `convert-nvgpu-to-nvvm` is in `--gpu-lower-to-nvvm-pipeline` and writes invalid IR for a conversion that the op lists as supported, but nothing was found that creates `nvgpu.truncf`. The maintainers may answer that the list is wrong, because NVVM has no such conversion; then the verifier should reject the op, as that of `nvgpu.extf` does for the opposite direction.

# [fuzzer-found][mlir][nvgpu] convert-nvgpu-to-nvvm generates invalid IR for nvgpu.truncf from f16 to f8E8M0FNU, which the op documents as supported

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`truncf.mlir`:
```mlir
func.func @cvt_float_f16_to_e8m0_rp(%in : vector<8xf16>) -> vector<8xf8E8M0FNU> {
  %out = nvgpu.truncf %in <{rnd = #nvvm.fp_rnd_mode<rp>}>
      : vector<8xf16> to vector<8xf8E8M0FNU>
  return %out : vector<8xf8E8M0FNU>
}
```

Command:
```console
$ mlir-opt truncf.mlir --convert-nvgpu-to-nvvm
```

This is `@cvt_float_f32_to_e8m0_rp` of `mlir/test/Conversion/NVGPUToNVVM/nvgpu-truncf.mlir`. I changed the source from `f32` to `f16` and return the result. I ran the commands shown here and below on the commit above.

## Expected behaviour

The op is converted. Its description lists the conversion under "Supported paths" (`NVGPUOps.td`, line 764): `f16  -> f8 (f8E4M3FN, f8E5M2, f8E8M0FNU)`. With `bf16` in place of `f16`, the pass writes four `nvvm.convert.bf16x2.to.f8x2` with `rnd = <rp>`. If the conversion is not meant to be supported, the verifier of the op should reject it.

## Actual behaviour

```
truncf.mlir:2:10: error: 'nvvm.convert.f16x2.to.f8x2' op Only 'f8E5M3FNU', 'f8E4M3FN', and 'f8E5M2' types are supported for conversions from f16x2 to f8x2.
  %out = nvgpu.truncf %in <{rnd = #nvvm.fp_rnd_mode<rp>}>
         ^
truncf.mlir:2:10: note: see current operation: %7 = "nvvm.convert.f16x2.to.f8x2"(%6) <{dstTy = f8E8M0FNU, pzo = false, relu = false, rnd = #nvvm.fp_rnd_mode<rn>, sat = #nvvm.sat_mode<none>}> : (vector<2xf16>) -> i16
```

With `--verify-each=false` the command succeeds, so the pass itself does not notice. The rounding mode `rp` of the op is lost as well: the new op has `rn`. A scalar `f16` with `rz` fails in the same way.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `nvgpu.truncf`, `nvgpu.truncf f8E8M0FNU`, `convert-nvgpu-to-nvvm f8E8M0`, `ConvertF16x2ToF8x2Op`, `nvvm.convert.f16x2.to.f8x2`, `f8E8M0FNU f16 conversion NVVM`, `lowerTruncf` on 2026-12-28; no report of this bug found.
- `nvgpu.truncf` and its lowering were added in PR #199700.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The lowering puts `f8E8M0FNU` into one class with `f8E4M3FN` and `f8E5M2`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/NVGPUToNVVM/NVGPUToNVVM.cpp#L1913-L1915

For an `f16` source, that class always becomes `nvvm.convert.f16x2.to.f8x2`, without the rounding mode:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/NVGPUToNVVM/NVGPUToNVVM.cpp#L2079-L2082

NVVM has conversions to `ue8m0` from `f32` and `bf16` only:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/llvm/include/llvm/IR/IntrinsicsNVVM.td#L2249-L2257

The verifier of `nvgpu.truncf` checks only the rounding mode for this result type. That of `nvgpu.extf` rejects the opposite conversion, `f8E8M0FNU` to `f16`, although the description lists it, too:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/NVGPU/IR/NVGPUDialect.cpp#L840-L845

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/NVGPU/IR/NVGPUDialect.cpp#L899-L902

**Possible fix direction (not tried):**

Extend `f16` to `f32`, which is exact, and use the conversion from `f32` with the rounding mode of the op. Or reject the pair in the verifier and take it out of the description.

</details>
