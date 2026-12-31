> **Draft note (delete before filing).** Draft, not filed. F618, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: a registered pass (`--spirv-unify-aliased-resource`, also run by IREE's SPIR-V pipeline) produces invalid IR on valid input. Missing a real producer.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][spirv] spirv-unify-aliased-resource emits width-mismatched spirv.Bitcast when the canonical vector is narrower than one source component

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

Caveats upfront:
- No real program or end-to-end compilation was found that produces this pair of aliased resources. No registered upstream pipeline runs `--spirv-unify-aliased-resource`; IREE runs it for WebGPU, Metal, and Vulkan on Apple, whose target descriptions do not enable FP64 (an integer pair such as `vector<2xi64>` with `vector<2xi16>` would take the same code path by code inspection, not run).
- It fails cleanly in IR verification rather than crashing or silently miscompiling.
- For the store counterpart (`ConvertStore`), an upstream test (`@store_different_element_width` in `unify-aliased-resource.mlir`) expects a clean legalization failure (`failed to legalize operation 'spirv.Store'`), so refusing unification or returning a legalization failure here would also be reasonable.

`narrow.mlir`:
```mlir
spirv.module Logical GLSL450 {
  spirv.GlobalVariable @var00_v2f64 bind(0, 0) {aliased} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<2xf64>, stride=16> [0])>, StorageBuffer>
  spirv.GlobalVariable @var00_v2f16 bind(0, 0) {aliased} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<2xf16>, stride=4> [0])>, StorageBuffer>

  spirv.func @vector_type_same_size_different_element_type(%i0: i32) -> vector<2xf64> "None" {
    %c0 = spirv.Constant 0 : i32

    %addr = spirv.mlir.addressof @var00_v2f64 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<2xf64>, stride=16> [0])>, StorageBuffer>
    %ac = spirv.AccessChain %addr[%c0, %i0] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<2xf64>, stride=16> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<vector<2xf64>, StorageBuffer>
    %val = spirv.Load "StorageBuffer" %ac :  vector<2xf64>

    spirv.ReturnValue %val : vector<2xf64>
  }
}
```

Command:
```console
$ mlir-opt narrow.mlir --spirv-unify-aliased-resource
```

This is `@vector_type_same_size_different_element_type` from `mlir/test/Dialect/SPIRV/Transforms/unify-aliased-resource.mlir`, with `vector<4xf32>` changed to `vector<2xf64>` and `vector<4xf16>` (stride 8) changed to `vector<2xf16>` (stride 4). The unmodified upstream test exits 0.

## Expected behaviour

Either the pass declines to unify the two aliased variables (or fails legalization cleanly, as `ConvertStore` does for incompatible element widths), or it combines enough canonical loads to match one 64-bit component before bitcasting.

## Actual behaviour

```
narrow.mlir:10:12: error: 'spirv.Bitcast' op mismatch in result type bitwidth 64 and operand type bitwidth 32
    %val = spirv.Load "StorageBuffer" %ac :  vector<2xf64>
           ^
narrow.mlir:10:12: note: see current operation: %16 = "spirv.Bitcast"(%5) : (vector<2xf16>) -> f64
```

With `--verify-each=false`, the pass exits 0 and emits four invalid 32-bit-to-64-bit `spirv.Bitcast` ops followed by an invalid 4-operand `spirv.CompositeConstruct` for a 2-element vector:
```mlir
%16 = "spirv.Bitcast"(%5) : (vector<2xf16>) -> f64
%17 = "spirv.Bitcast"(%9) : (vector<2xf16>) -> f64
%18 = "spirv.Bitcast"(%12) : (vector<2xf16>) -> f64
%19 = "spirv.Bitcast"(%15) : (vector<2xf16>) -> f64
%20 = "spirv.CompositeConstruct"(%16, %17, %18, %19) : (f64, f64, f64, f64) -> vector<2xf64>
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `UnifyAliasedResourcePass`, `spirv-unify-aliased-resource` and checked commits to `UnifyAliasedResourcePass.cpp` on 2026-12-29; no report of this bug found.
- PR #241722 (merged 2026-11-18) fixed a related `spirv.CompositeConstruct` bug in `ConvertLoad` when both vectors have the same total bitwidth.
- PR #239584 (open as of 2026-12-29) modifies `UnifyAliasedResourcePass` to prefer scalar storage for WebGPU; its diff does not change the `count` calculation or `if (count > 1)` check.
- Issue #256560 (open, 2026-12-27) is a separate bug in the same pass (wrong component index when reading a scalar from a vector).

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`deduceCanonicalResource` selects `@var00_v2f16` (32 bits) because the vector widths are divisible (`128 % 32 == 0`) and the scalar element widths are divisible (`64 % 16 == 0`); it does not check whether the canonical vector is at least as wide as one element of the other vectors:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/Transforms/UnifyAliasedResourcePass.cpp#L123-L138

In `ConvertLoad`, `dstNumBytes` is 4 (`vector<2xf16>`) and `srcElemVecType.getElementTypeBitWidth() / 8` is 8 (`f64`), so integer division computes `count = 4 / 8 = 0`. Because the branch only checks `if (count > 1)`, `count == 0` falls through to scalar `f64` and emits a 32-bit-to-64-bit `spirv.Bitcast` for each of the four loaded `vector<2xf16>` chunks, then feeds all four results into `spirv.CompositeConstruct`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/Transforms/UnifyAliasedResourcePass.cpp#L521-L539

By contrast, `ConvertStore` explicitly rejects differing element bitwidths:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/Transforms/UnifyAliasedResourcePass.cpp#L568-L572

**Possible fix direction (not tried):**

Reject unification in `deduceCanonicalResource` (or return `notifyMatchFailure` in `ConvertLoad`) when `dstNumBytes` is smaller than `srcElemVecType.getElementTypeBitWidth() / 8`, or pack multiple canonical loads together before bitcasting to each source component.

</details>
