> Draft, not filed. I do not plan to file it unless someone asks. F367.
> Lower because no program was found that computes in 8-bit floats. In a review, a maintainer said that small floats would generally be emulated earlier: with `arith-emulate-unsupported-floats` before it, the conversion succeeds and writes `f32` ops, and IREE runs a pass of that kind before it converts to SPIR-V. `convert-arith-to-spirv` has the same problem with `arith.mulf` on `f8E4M3FN`. The pass succeeds and leaves invalid IR, which the verifier then reports; I saw no crash and no wrong value.
> Upstream's vectorizer writes `vector.fma` on `f8E4M3FN` if the result of the convolution is `f8E4M3FN`. These ops are 3-D; after the test-only pass `test-spirv-vector-unrolling` they have 4 elements and give the same error. I found no production pipeline that does this.

# [fuzzer-found][mlir][SPIR-V][vector] convert-vector-to-spirv creates spirv.GL.Fma/CL.fma with operands that they do not accept for vector.fma on f8 and bf16 (invalid IR)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`fma.mlir`:
```mlir
func.func @fma(%a: vector<4xf8E4M3FN>, %b: vector<4xf8E4M3FN>, %c: vector<4xf8E4M3FN>) -> vector<4xf8E4M3FN> {
  %0 = vector.fma %a, %b, %c: vector<4xf8E4M3FN>
  return %0 : vector<4xf8E4M3FN>
}
```

`bf16.mlir`, for a target that supports the type `bf16`:
```mlir
module attributes { spirv.target_env = #spirv.target_env<#spirv.vce<v1.0, [Shader, BFloat16TypeKHR], [SPV_KHR_bfloat16]>, #spirv.resource_limits<>> } {
  func.func @fma(%a: vector<4xbf16>, %b: vector<4xbf16>, %c: vector<4xbf16>) -> vector<4xbf16> {
    %0 = vector.fma %a, %b, %c: vector<4xbf16>
    return %0 : vector<4xbf16>
  }
}
```

Commands:
```console
$ mlir-opt fma.mlir --convert-vector-to-spirv
$ mlir-opt bf16.mlir --convert-vector-to-spirv
```

`fma.mlir` is `@fma` of `mlir/test/Conversion/VectorToSPIRV/vector-to-spirv.mlir` with another element type. I ran the commands on the commit above.

## Expected behaviour

The pattern does not match, and `vector.fma` stays as it is. That is what happens for `vector<4xf64>` with the default target.

## Actual behaviour

```
fma.mlir:2:8: error: 'spirv.GL.Fma' op operand #0 must be 16/32/64-bit float or fixed-length vector of 16/32/64-bit float values of length 2/3/4/8/16 of ranks 1, but got 'vector<4xi32>'
bf16.mlir:3:10: error: 'spirv.GL.Fma' op operand #0 must be 16/32/64-bit float or fixed-length vector of 16/32/64-bit float values of length 2/3/4/8/16 of ranks 1, but got 'vector<4xbf16>'
```

With a `Kernel` target, it is `spirv.CL.fma`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `VectorFmaOpConvert`, `vector.fma spirv`, `spirv.GL.Fma i32`, `convert-vector-to-spirv f8`, `convert-vector-to-spirv vector.fma`, `convert-vector-to-spirv invalid IR`, `vector.fma bf16 spirv` on 2026-12-25; no report of this bug found.
- PR #148811 (merged 2025-07-30) introduced the conversion of 8-bit floats to integers. A comment in its review says that small floats would generally be emulated in software earlier.
- PR #223517 (merged 2026-10-19) fixed a crash in `convert-arith-to-spirv` that came from the same conversion, for constants.
- PR #242751 (open) makes some patterns in `ArithToSPIRV` skip types that their SPIR-V ops do not take, for tensors.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The pattern only checks that the type can be converted, not what it becomes:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/VectorToSPIRV/VectorToSPIRV.cpp#L285-L294

The type converter represents 8-bit floats by integers of the same width, which are widened to `i32` if the target has no `Int8`:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/SPIRV/Transforms/SPIRVConversion.cpp#L399-L405

**Possible fix direction (not tried):**

Return a match failure unless the element type of the converted type is a 16-, 32- or 64-bit IEEE float.

</details>
