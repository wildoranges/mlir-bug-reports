> **Draft note (delete before filing).** Draft, not filed. F405, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: the pass asserts on valid IR, and IREE's pipeline to ROCm runs it and produces the masked load itself, from a transfer read. The fat raw buffer of `index` elements comes from the hand-written kernel; that decides the tier.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][AMDGPU] amdgpu-maskedload-to-load asserts on vector.maskedload of index elements

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`maskedload.mlir`:
```mlir
func.func @transfer_to_maskedload_fatrawbuffer(%mem : memref<8x8xindex, #amdgpu.address_space<fat_raw_buffer>>, %idx : index, %mask : vector<4xi1>, %passthru : vector<4xindex>) -> vector<4xindex> {
  %res = vector.maskedload %mem[%idx, %idx], %mask, %passthru : memref<8x8xindex, #amdgpu.address_space<fat_raw_buffer>>, vector<4xi1>, vector<4xindex> into vector<4xindex>
  return %res : vector<4xindex>
}
```

Command:
```console
$ mlir-opt maskedload.mlir --amdgpu-maskedload-to-load
```

This is the first function of `mlir/test/Dialect/AMDGPU/maskedload-to-load.mlir`. I only changed the element type from `f32` to `index`.

## Expected behaviour

The load is rewritten, as it is with `i64`, or the pattern does not match. With a mask that is a broadcast `i1`, the pass rewrites a load of `index` elements. The upstream tests of `--convert-vector-to-llvm` have a `vector.maskedload` of `index` elements, too (`@masked_load_index` in `vector-to-llvm-interface.mlir`).

## Actual behaviour

```
Types.cpp:125: unsigned int mlir::Type::getIntOrFloatBitWidth() const: Assertion `isIntOrFloat() && "only integers and floats have a bitwidth"' failed.
```

The assertion is reached from `MaskedLoadLowering::matchAndRewrite` (`MaskedloadToLoad.cpp:105`).

IREE's lowering to ROCm (`iree-codegen-lower-to-rocm-gpu`, checked with `iree-opt` of IREE `d7527a5cff72`) runs this pass. It stops at the same assertion for a hand-written kernel in which each of 64 threads does a masked `vector.transfer_read` and a `vector.transfer_write` within its own row of a 64×8 fat raw buffer of `index` elements. An earlier pass of the pipeline turns the read into `vector.maskedload`. With `i64` elements, the lowering succeeds.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `amdgpu-maskedload-to-load`, `MaskedloadToLoad`, `MaskedLoadLowering index`, `maskedload fat_raw_buffer index element type` on 2026-12-28; no report of this bug found.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The pattern asks for the bit width of the element type without checking the type. `index` has no fixed width:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/AMDGPU/Transforms/MaskedloadToLoad.cpp#L103-L106

The width is used for the linearized offset and for the number of elements in a 32-bit word:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/AMDGPU/Transforms/MaskedloadToLoad.cpp#L115-L119
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/AMDGPU/Transforms/MaskedloadToLoad.cpp#L135-L136

**Possible fix direction (not tried):**

Take the width from the data layout, or return failure if the element type is neither an integer nor a float.

</details>
