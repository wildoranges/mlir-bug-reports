> Draft, not filed. I do not plan to file it unless someone asks. F404.
> Lower because the option is off by default and no pipeline was found that turns it on (IREE uses the patterns with `allowPackedF16Rtz=false`). An upstream pass does write the input.
> [F264](../../high-priority/reports/arith-to-amdgpu-truncf-0d-vector.md) has the assertion of the same pattern on 0-D vectors, and [F403](arith-to-amdgpu-packed-f16-ignores-rounding-mode.md) is about its rounding mode. Each needs a change of its own; they could be fixed together.

# [fuzzer-found][mlir][AMDGPU] convert-arith-to-amdgpu with allow-packed-f16-round-to-zero writes invalid IR for arith.truncf of fixed-length vectors of rank two or greater

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`trunc.mlir`:
```mlir
func.func @vector_trunc_short(%v: vector<2x2xf32>) -> vector<2x2xf16> {
  %w = arith.truncf %v : vector<2x2xf32> to vector<2x2xf16>
  return %w : vector<2x2xf16>
}
```

Command:
```console
$ mlir-opt trunc.mlir --convert-arith-to-amdgpu="arch=amdgpu9.42-amd-amdhsa allow-packed-f16-round-to-zero=true"
```

This is `@vector_trunc_short` of `mlir/test/Conversion/ArithToAMDGPU/16-bit-floats.mlir`, with the command of that test. I only changed the vectors from `2x` to `2x2x`.

`--affine-super-vectorize` writes such vectors. This loop nest gives the same error:

```mlir
func.func @narrow(%in: memref<8x16xf32>, %out: memref<8x16xf16>) {
  affine.for %i = 0 to 8 {
    affine.for %j = 0 to 16 {
      %0 = affine.load %in[%i, %j] : memref<8x16xf32>
      %1 = arith.truncf %0 : f32 to f16
      affine.store %1, %out[%i, %j] : memref<8x16xf16>
    }
  }
  return
}
```

```console
$ mlir-opt loop.mlir --affine-super-vectorize=virtual-vector-size=4,8 --convert-arith-to-amdgpu="arch=amdgpu9.42-amd-amdhsa allow-packed-f16-round-to-zero=true"
```

## Expected behaviour

The op is converted, as it is for 8-bit floats (`@vector_trunc_long_2d` in `8-bit-floats.mlir`). The pattern has code for vectors of rank greater than 1.

## Actual behaviour

```
trunc.mlir:2:8: error: 'vector.insert_strided_slice' op expected offsets of same size as destination vector rank
  %w = arith.truncf %v : vector<2x2xf32> to vector<2x2xf16>
       ^
trunc.mlir:2:8: note: see current operation: %4 = "vector.insert_strided_slice"(%3, %0) <{offsets = [0], strides = [1]}> : (vector<2xf16>, vector<2x2xf16>) -> vector<2x2xf16>
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `TruncfToFloat16RewritePattern`, `ArithToAMDGPU truncf`, `allow-packed-f16-round-to-zero`, `ArithToAMDGPU multi-dimensional vector f16` on 2026-12-28; no report of this bug found.
- Same pass, other ops: #252334 and #252335 (`arith.scaling_extf` and `arith.scaling_truncf`, open). PR #252592 (open) does not change this pattern.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The pattern flattens the input to one dimension, but creates the vector for the result with the original type. It then inserts each pair with one offset:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/ArithToAMDGPU/ArithToAMDGPU.cpp#L377-L413

The pattern for 8-bit floats creates a flat result, and the `vector.shape_cast` at its end restores the shape:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/ArithToAMDGPU/ArithToAMDGPU.cpp#L310-L343

**Possible fix direction (not tried):**

Create the result with the flat type here, too. The `vector.shape_cast` at the end of this pattern is already there.

</details>
