> **Draft, not filed.** F365, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High because of condition 3 alone: `convert-nvgpu-to-nvvm` is the first pass of `--gpu-lower-to-nvvm-pipeline`, and the wrong result is plain in its output and was shown by execution.
> Against it: no code was found that writes `nvgpu.extf` or `nvgpu.truncf` with `relu`, and the op descriptions do not say what `relu` means. Upstream may prefer to reject these cases in the verifier. If that weighs more, this belongs on the mid-priority list. Nothing was run on a GPU; the build has no NVPTX target.

# [fuzzer-found][mlir][nvgpu] convert-nvgpu-to-nvvm drops relu on f16/bf16 to f32 and f32 to f64 extensions, and on f64 to f32/f16/bf16 truncations (negative values are not clamped)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`relu.mlir`:
```mlir
func.func @fpext_f16_to_f32(%in : vector<4xf16>) -> vector<4xf32> {
  %out = nvgpu.extf %in <{relu = true}> : vector<4xf16> to vector<4xf32>
  return %out : vector<4xf32>
}
func.func @fptrunc_f64_to_f32(%arg0 : vector<4xf64>) -> vector<4xf32> {
  %out = nvgpu.truncf %arg0 <{relu = true}> : vector<4xf64> to vector<4xf32>
  return %out : vector<4xf32>
}
```

Command:
```console
$ mlir-opt relu.mlir --convert-nvgpu-to-nvvm
```

The functions are from `mlir/test/Conversion/NVGPUToNVVM/nvgpu-extf.mlir` and `nvgpu-truncf.mlir`; I only added `relu`. I ran the commands shown here and below on the commit above.

## Expected behaviour

Negative elements become 0. NVGPU does not define its `relu` property, but the NVVM conversion that `nvgpu.truncf` from `f32` to `f16` becomes does: "The `relu` attribute clamps negative results to 0" (`NVVMOps.td`, line 2614 on this commit). For narrower types the attribute is kept: `nvgpu.extf` with `relu` from `f8E4M3FN` to `f32` becomes `nvvm.convert.f8x2.to.f16x2 ... relu = true` and `llvm.fpext`, and `nvgpu.truncf` with `relu` from `f32` to `f16` becomes `nvvm.convert.f32x2.to.f16x2 ... relu = true`. If `relu` is not meant to be supported here, the op should be rejected.

## Actual behaviour

The pass succeeds, and nothing is left of `relu`:

```mlir
module {
  func.func @fpext_f16_to_f32(%arg0: vector<4xf16>) -> vector<4xf32> {
    %0 = llvm.fpext %arg0 : vector<4xf16> to vector<4xf32>
    return %0 : vector<4xf32>
  }
  func.func @fptrunc_f64_to_f32(%arg0: vector<4xf64>) -> vector<4xf32> {
    %0 = llvm.fptrunc %arg0 : vector<4xf64> to vector<4xf32>
    return %0 : vector<4xf32>
  }
}
```

The result has no op specific to a GPU, so it can be run on the CPU. `run.mlir`:
```mlir
func.func @main() {
  %a = arith.constant dense<[-1.0, 2.0, -3.0, 4.0]> : vector<4xf16>
  %b = nvgpu.extf %a <{relu = true}> : vector<4xf16> to vector<4xf32>
  vector.print %b : vector<4xf32>
  %c = arith.constant dense<[-1.0, 2.0, -3.0, 4.0]> : vector<4xf64>
  %d = nvgpu.truncf %c <{relu = true}> : vector<4xf64> to vector<4xf32>
  vector.print %d : vector<4xf32>
  return
}
```

```console
$ mlir-opt run.mlir --convert-nvgpu-to-nvvm --convert-vector-to-scf --convert-scf-to-cf --convert-vector-to-llvm --convert-arith-to-llvm --convert-cf-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts | mlir-runner -e main -entry-point-result=void -shared-libs=$LLVM_BUILD/lib/libmlir_runner_utils.so,$LLVM_BUILD/lib/libmlir_c_runner_utils.so
( -1, 2, -3, 4 )
( -1, 2, -3, 4 )
```

Both lines should be `( 0, 2, 0, 4 )`.

I also looked at the output for `nvgpu.extf` from `bf16` to `f32`, from `f32` to `f64` and from a scalar `f16` to `f32`, and for `nvgpu.truncf` from `f64` to `f16` and `bf16`. They lose `relu` too. I did not execute these.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `nvgpu.extf`, `mlir nvgpu extf relu`, `convert-nvgpu-to-nvvm extf`, `nvgpu relu bf16`, `"nvgpu.truncf" relu` on 2026-12-25; no report of this bug found.
- The two ops and their lowering were added in PR #199700.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

If the source of `nvgpu.extf` has at least 16 bits and the result at least 32, `lowerExtf` creates an `llvm.fpext` and returns. `relu` is only used further down, for the narrow sources:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/NVGPUToNVVM/NVGPUToNVVM.cpp#L2350-L2360

`lowerTruncf` does the same for an `f64` source and a result of at least 16 bits:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/NVGPUToNVVM/NVGPUToNVVM.cpp#L2139-L2147

The verifier of `nvgpu.extf` rejects `relu` only for a `bf16` result:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/NVGPU/IR/NVGPUDialect.cpp#L907-L908

**Possible fix direction (not tried):**

Clamp the result at 0 in both branches if `relu` is set, or reject `relu` for these types in the verifiers.

</details>
