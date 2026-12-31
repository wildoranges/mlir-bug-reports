> **Draft, not filed.** F393, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 2: an unmodified upstream test silently gives wrong code.
> Against it: no pipeline was found that writes this pair of strides. The lowering paths that were read use tight strides for `StorageBuffer`; the parser and the deserializer keep the stride that they are given. The stride of 16 may be a slip in the test (it is there since the first commit, and neither its message nor the review says why), and the answer may be that the pass is for tight arrays only. The CHECK lines of the test expect the wrong code. The wrong address was read from the output, not executed. Without condition 2 this would be mid priority, like F330 in the same pass.
> Same file as F159, F160 and F330, other causes. IREE runs the pass (for Metal, WebGPU, and Vulkan on Apple; read from its source), but the arrays that were found there are tight, so do not name IREE.

# [fuzzer-found][mlir][spirv] spirv-unify-aliased-resource ignores the strides of the runtime arrays that it joins (reads the wrong address)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`alias.mlir`:
```mlir
spirv.module Logical GLSL450 {
  spirv.GlobalVariable @var01_v2f2 bind(0, 1) {aliased} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<2xf32>, stride=16> [0])>, StorageBuffer>
  spirv.GlobalVariable @var01_i64 bind(0, 1) {aliased} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<i64, stride=8> [0])>, StorageBuffer>

  spirv.func @load_mixed_scalar_vector_primitive_types(%i0: i32) -> i64 "None" {
    %c0 = spirv.Constant 0 : i32

    %addr = spirv.mlir.addressof @var01_i64 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<i64, stride=8> [0])>, StorageBuffer>
    %ac = spirv.AccessChain %addr[%c0, %i0] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<i64, stride=8> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<i64, StorageBuffer>
    %val = spirv.Load "StorageBuffer" %ac : i64

    spirv.ReturnValue %val : i64
  }
}
```

Command:
```console
$ mlir-opt alias.mlir --spirv-unify-aliased-resource
```

This is the second test with the name `@load_mixed_scalar_vector_primitive_types` in `mlir/test/Dialect/SPIRV/Transforms/unify-aliased-resource.mlir`, unchanged. I ran the command on the commit above.

## Expected behaviour

The function loads element `%i0` of an array of `i64` with a stride of 8 bytes, so it reads 8 bytes at byte offset `8 * %i0`.

The array of `vector<2xf32>` has a stride of 16 bytes. For an odd `%i0`, the `i64` lies in the padding between two elements of that array, and no index into that array reaches it. The pass should not join the two variables.

## Actual behaviour

The pass keeps `@var01_v2f2` and uses the old index for it (types shortened):

```mlir
      %cst1_i32 = spirv.Constant 1 : i32
      %0 = spirv.SDiv %arg0, %cst1_i32 : i32
      %1 = spirv.SMod %arg0, %cst1_i32 : i32
      %2 = spirv.AccessChain %var01_v2f2_addr[%cst0_i32, %0, %1]
      %3 = spirv.Load "StorageBuffer" %2 : f32
      %cst1_i32_0 = spirv.Constant 1 : i32
      %4 = spirv.IAdd %1, %cst1_i32_0 : i32
      %5 = spirv.AccessChain %var01_v2f2_addr[%cst0_i32, %0, %4]
      %6 = spirv.Load "StorageBuffer" %5 : f32
```

This reads 8 bytes at byte offset `16 * %i0`. If a buffer of 32 bytes holds the `i64` values 10, 11, 12, 13 and `%i0` is 1, the input returns 11 and the output returns 12.

If the stride of the first array is 8, the same output is right. Two arrays of `f32` with the strides 16 and 4 are joined too: the index is unchanged, and the offset changes from `4 * %i0` to `16 * %i0`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `spirv-unify-aliased-resource stride`, `UnifyAliasedResourcePass`, `spirv ArrayStride aliased resource`, `unify aliased resource rtarray stride`, `spirv-unify-aliased-resource miscompile` on 2026-12-25; no report of this bug found.
- PR #239584 (open) changes which variable the same pass keeps for WebGPU. It does not look at the strides.
- The test was added in d9728a9baa49 (D131207).

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`getRuntimeArrayElementType` returns only the element type of the runtime array, and `recordIfUnifiable` decides from the element types alone:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/SPIRV/Transforms/UnifyAliasedResourcePass.cpp#L69-L75

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/SPIRV/Transforms/UnifyAliasedResourcePass.cpp#L279-L295

`ConvertAccessChain` then scales the index by the ratio of the sizes of the elements:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/SPIRV/Transforms/UnifyAliasedResourcePass.cpp#L396-L406

The strides are valid. The SPIR-V specification asks for a stride greater than zero that does not make elements overlap, and the Vulkan specification for a multiple of the alignment, which is 8 for `vector<2xf32>` and for `i64`. Two `StorageBuffer` variables at one binding may have different element types if both are `Aliased`.

The lowering paths in MLIR that I read write tight strides for `StorageBuffer`. The parser and the deserializer accept other strides.

**Possible fix direction:**

Do not join the variables if a stride differs from the size of the element. I have not tried it. The test has to change with it.

</details>
