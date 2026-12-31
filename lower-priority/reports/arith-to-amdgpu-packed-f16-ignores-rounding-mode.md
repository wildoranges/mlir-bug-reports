> Draft, not filed. I do not plan to file it unless someone asks. F403.
> Lower because the option is off by default and no pipeline was found that turns it on (IREE uses the patterns with `allowPackedF16Rtz=false`). `arith-expand` can copy an explicit rounding mode from `arith.scaling_truncf` to an f32 to f16 `arith.truncf`. The maintainers may answer that the option is meant to allow round-to-zero for every truncation; its description does not say so.
> [F404](arith-to-amdgpu-packed-f16-multi-dim-vectors.md) is another bug in this pattern, with a different fix.

# [fuzzer-found][mlir][AMDGPU] convert-arith-to-amdgpu with allow-packed-f16-round-to-zero ignores an explicit rounding mode on arith.truncf

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`trunc.mlir`:
```mlir
func.func @vector_trunc_short(%v: vector<2xf32>) -> vector<2xf16> {
  %w = arith.truncf %v to_nearest_even : vector<2xf32> to vector<2xf16>
  return %w : vector<2xf16>
}
```

Command:
```console
$ mlir-opt trunc.mlir --convert-arith-to-amdgpu="arch=amdgpu9.42-amd-amdhsa allow-packed-f16-round-to-zero=true"
```

This is `@vector_trunc_short` of `mlir/test/Conversion/ArithToAMDGPU/16-bit-floats.mlir`, with the command of that test. I only added `to_nearest_even`.

## Expected behaviour

The op is not converted, because the packed instruction rounds toward zero. The pattern for 8-bit floats in the same file does not convert an `arith.truncf` with a rounding mode. Without a rounding mode, the conversion is fine: the `arith` dialect leaves the runtime rounding to the backend then.

## Actual behaviour

```mlir
module {
  func.func @vector_trunc_short(%arg0: vector<2xf32>) -> vector<2xf16> {
    %0 = vector.extract %arg0[0] : f32 from vector<2xf32>
    %1 = vector.extract %arg0[1] : f32 from vector<2xf32>
    %2 = rocdl.cvt.pkrtz %0, %1 : vector<2xf16>
    return %2 : vector<2xf16>
  }
}
```

The output is the same as for `toward_zero`. For example, 1.000732421875 (1 + 3/4096) lies between the f16 values 1 and 1.0009765625, three quarters of the way up: `to_nearest_even` asks for 1.0009765625, and rounding toward zero gives 1. I worked this out by hand and did not run it on a GPU.

A scalar `arith.truncf %v upward : f32 to f16` is converted to `rocdl.cvt.pkrtz`, too. `--arith-expand` writes such an op when it expands this function, and the conversion after it then drops the rounding mode:

```mlir
func.func @scaled(%v: f32, %scale: f8E8M0FNU) -> f16 {
  %r = arith.scaling_truncf %v, %scale upward : f32, f8E8M0FNU to f16
  return %r : f16
}
```

```console
$ mlir-opt scaled.mlir --arith-expand --convert-arith-to-amdgpu="arch=amdgpu9.42-amd-amdhsa allow-packed-f16-round-to-zero=true"
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `TruncfToFloat16RewritePattern`, `ArithToAMDGPU truncf`, `allow-packed-f16-round-to-zero`, `cvt.pkrtz roundingmode`, `arith.truncf rounding mode ignored` on 2026-12-28; no report of this bug found.
- #252247 reports the same omission in another place, the f4E2M1 expansion of `arith-expand`. Its fix, PR #255651 (open), makes that pattern decline the modes that it does not support. It changes `ExpandOps.cpp` and `expand-ops.mlir`, and leaves ArithToAMDGPU unchanged.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The pattern skips scalable vectors and checks the element types, but not the rounding mode. It then creates `rocdl.cvt.pkrtz` for scalars and for vectors:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/ArithToAMDGPU/ArithToAMDGPU.cpp#L349-L403

The pattern for 8-bit floats begins with a check of the rounding mode:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/ArithToAMDGPU/ArithToAMDGPU.cpp#L260-L262

**Possible fix direction (not tried):**

Return failure if the op has a rounding mode other than `toward_zero`.

</details>
