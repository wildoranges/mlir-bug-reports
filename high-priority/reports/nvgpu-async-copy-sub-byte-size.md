> **Draft, not filed.** F454, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High because an unmodified upstream test gets wrong code silently, in a pass that `--gpu-lower-to-nvvm-pipeline` runs, and because the wrong size is plain in the output.
> This is what is left after PR #246585 (merged 2026-11-30), which names the same cause and repaired only `createAsyncGroups`. Look at that PR again before filing.
> Against it: that test expects the size that I call wrong, so upstream may answer that `i4` is meant to be packed here; then the addresses are wrong instead. Upstream's own `createAsyncGroups` no longer writes such copies. A pass of IREE does, but no pipeline of IREE uses it at the version looked at. Nothing was run on a GPU.

# [fuzzer-found][mlir][nvgpu] nvgpu.device_async_copy of i4 or i1 elements copies only a part of them

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`copy.mlir`:
```mlir
func.func @async_cp_i4(
  %src: memref<128x64xi4>, %dst: memref<128x128xi4, 3>, %i : index) -> !nvgpu.device.async.token {
  %0 = nvgpu.device_async_copy %src[%i, %i], %dst[%i, %i], 32 : memref<128x64xi4> to memref<128x128xi4, 3>
  return %0 : !nvgpu.device.async.token
}
```

Command:
```console
$ mlir-opt copy.mlir --convert-nvgpu-to-nvvm
```

This is `@async_cp_i4` of `mlir/test/Conversion/NVGPUToNVVM/nvgpu-to-nvvm.mlir`, unmodified. I ran the commands shown here and below on the commit above.

## Expected behaviour

All 32 elements are copied, or the op is rejected. An `i4` element of a memref takes one byte in the LLVM lowering, so the 32 elements take 32 bytes. `cp.async` cannot copy that many at once, and the verifier should reject the op as it rejects other sizes than 4, 8 and 16 bytes.

## Actual behaviour

The pass succeeds and copies 16 bytes. Elements 16 to 31 are not copied:

```mlir
    %7 = llvm.getelementptr %3[%6] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, i4
    ...
    %12 = llvm.getelementptr %8[%11] : (!llvm.ptr, i64) -> !llvm.ptr, i4
    %13 = llvm.addrspacecast %12 : !llvm.ptr to !llvm.ptr<1>
    nvvm.cp.async.shared.global %7, %13, 16, cache = ca : !llvm.ptr<3>, !llvm.ptr<1>
```

The two `getelementptr` advance by one byte for each `i4`. The size counts two elements for each byte. The CHECK lines of the test expect both. If the elements were meant to be packed, the size would be right and the addresses would be wrong for every index other than 0.

With `i1` in place of `i4`, the pass copies 4 bytes for 32 elements.

The verifier uses the same formula, and the division truncates. So it also accepts one element of type `i135`, of which 16 of 17 bytes are copied. That is the input that the tool found.

I did not run this on a GPU.

PR #246585 (merged 2026-11-30) describes this cause and stopped `createAsyncGroups` from creating such copies. The lowering, the verifier and the test still have the wrong size, and this report is about them.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `nvgpu.device_async_copy`, `NVGPUAsyncCopyLowering`, `device_async_copy i1`, `device_async_copy sub-byte`, `nvgpu async copy sub-byte elements`, `DeviceAsyncCopyOp verify`, `nvvm.cp.async wrong size`, `"Requested copy elements"` on 2026-12-28. PR #246585 is the only one that names this cause; I found no issue for the lowering or the verifier.
- PR #246585: "sub-byte elements were copied with a wrong size". It changed `CreateAsyncGroups.cpp` and its test only.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The lowering computes the size from the bit width of the element type:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/NVGPUToNVVM/NVGPUToNVVM.cpp#L862-L864

The verifier does the same, so it accepts the op when this number is 4, 8 or 16:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/NVGPU/IR/NVGPUDialect.cpp#L79-L81

`createAsyncGroups` states the condition under which this is right, and checks it: "sub-byte elements are stored in whole bytes".

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/NVGPU/Transforms/CreateAsyncGroups.cpp#L182-L190

To see where the elements lie, I ran a program on the CPU that views 32 bytes as `memref<32xi4>`, sets element k to k mod 8, copies the first 16 bytes to a second buffer that is filled with -1, and prints its 32 elements: `( 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, -1, -1, ... )`. This program has no async copy.

**Possible fix direction (not tried):**

Round the element size up to whole bytes in both places, so that the verifier rejects copies that do not amount to 4, 8 or 16 bytes. `@async_cp_i4` would then have to copy 16 elements.

</details>
