> Draft, not filed. I do not plan to file it unless someone asks. F402.
> Lower because nothing was found that writes a mask above 31: the two upstream patterns that create the op stay within 0 to 31. The op does not document a range, so the maintainers may prefer a verifier to a change of the lowering.

# [fuzzer-found][mlir][AMDGPU] convert-amdgpu-to-rocdl lets high bits of the amdgpu.swizzle_bitmode AND mask change the mode (-1) or the OR mask (63)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`swizzle.mlir`:
```mlir
func.func @test_swizzle_i32(%arg0 : i32) -> i32 {
  %0 = amdgpu.swizzle_bitmode %arg0 -1 0 1 : i32
  return %0 : i32
}
```

Command:
```console
$ mlir-opt swizzle.mlir --convert-amdgpu-to-rocdl=arch=amdgpu9.42-amd-amdhsa
```

This is `@test_swizzle_i32` of `mlir/test/Conversion/AMDGPUToROCDL/swizzle.mlir`. I only changed the masks from `1 2 4` to `-1 0 1`: keep all bits of the lane ID, then flip bit 0.

## Expected behaviour

The offset is the one for the masks `31 0 1`, because a lane ID has 5 bits in this mode: `31 | (0 << 5) | (1 << 10) = 1055`, which swaps neighbouring lanes. Or the op is rejected if its masks have to be between 0 and 31.

## Actual behaviour

```mlir
module {
  func.func @test_swizzle_i32(%arg0: i32) -> i32 {
    %0 = llvm.mlir.constant(-1 : i32) : i32
    %1 = rocdl.ds_swizzle %arg0, %0 : (i32, i32) -> i32
    return %1 : i32
  }
}
```

All 16 bits of the offset field are set, bit 15 among them, so this is not a bitmode swizzle any more.

| masks | offset | lanes 0, 1, 2, 3 read |
|---|---|---|
| `31 0 1` | 1055 | 1, 0, 3, 2 |
| `63 0 1` | 1087 | 0, 0, 2, 2 |
| `-1 0 1` | -1 | not a bitmode swizzle |

With `63`, the sixth bit of the and-mask becomes the lowest bit of the or-mask. I ran the pass with all three; the lanes are worked out by hand from the offsets, nothing was run on a GPU.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `swizzle_bitmode`, `SwizzleBitModeOp`, `AMDGPUSwizzleBitModeLowering`, `ds_swizzle mask range mlir amdgpu` on 2026-12-28; no report of this bug found.
- #180461 was an assertion in the same pattern, for values whose width is not a multiple of 32 bits. PR #183825 added padding in the shared decomposition helper. It is not about the masks.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The three masks are 32-bit attributes and are shifted and combined as they are. The comment above says that bit 15 is 0, but nothing makes sure of it:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/AMDGPUToROCDL/LanePatterns.cpp#L207-L214

The op has no range check for the masks, and its description gives no range. The layout of the fields is in `SIDefines.h`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/llvm/lib/Target/AMDGPU/SIDefines.h#L1214-L1222

From GFX9 on, the instruction printer reads the offsets from 0xE000 to 0xFFFF as FFT mode. It prints 0xFFFF as `swizzle(FFT,31)`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/llvm/lib/Target/AMDGPU/MCTargetDesc/AMDGPUInstPrinter.cpp#L1778-L1782

**Possible fix direction (not tried):**

Mask each value with `0x1f` before packing, or add a check to the op that rejects masks above 31.

</details>
