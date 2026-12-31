# [fuzzer-found][mlir][spirv] spirv-unify-aliased-resource uses the wrong component index when it reads a scalar from a vector with narrower components (every odd element is wrong)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`alias.mlir`:
```mlir
spirv.module Logical GLSL450 {
  spirv.GlobalVariable @var01_v4f32 bind(0, 1) {aliased} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xf32>, stride=16> [0])>, StorageBuffer>
  spirv.GlobalVariable @var01_i64 bind(0, 1) {aliased} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<i64, stride=8> [0])>, StorageBuffer>

  spirv.func @load_mixed_scalar_vector_primitive_types(%i0: i32) -> i64 "None" {
    %c0 = spirv.Constant 0 : i32

    %addr2 = spirv.mlir.addressof @var01_i64 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<i64, stride=8> [0])>, StorageBuffer>
    %ac2 = spirv.AccessChain %addr2[%c0, %i0] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<i64, stride=8> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<i64, StorageBuffer>
    %i64val = spirv.Load "StorageBuffer" %ac2 : i64

    spirv.ReturnValue %i64val : i64
  }
}
```

Command:
```console
$ mlir-opt alias.mlir --spirv-unify-aliased-resource
```

This is the first test with the name `@load_mixed_scalar_vector_primitive_types` in `mlir/test/Dialect/SPIRV/Transforms/unify-aliased-resource.mlir`, cut down to the load of the `i64`. The test as it stands gives the same wrong indices. I ran both on the commit above.

## Expected behaviour

The function loads element `%i0` of a tight array of `i64`, which is 8 bytes at byte offset `8 * %i0`. In the array of `vector<4xf32>` these are the components `(%i0 % 2) * 2` and `(%i0 % 2) * 2 + 1` of the vector `%i0 / 2`.

## Actual behaviour

The pass reads the components `%i0 % 2` and `%i0 % 2 + 1` (types shortened):

```mlir
      %cst2_i32 = spirv.Constant 2 : i32
      %0 = spirv.SDiv %arg0, %cst2_i32 : i32
      %1 = spirv.SMod %arg0, %cst2_i32 : i32
      %2 = spirv.AccessChain %var01_v4f32_addr[%cst0_i32, %0, %1]
      %3 = spirv.Load "StorageBuffer" %2 : f32
      %cst1_i32 = spirv.Constant 1 : i32
      %4 = spirv.IAdd %1, %cst1_i32 : i32
      %5 = spirv.AccessChain %var01_v4f32_addr[%cst0_i32, %0, %4]
      %6 = spirv.Load "StorageBuffer" %5 : f32
      %7 = spirv.CompositeConstruct %3, %6 : (f32, f32) -> vector<2xf32>
      %8 = spirv.Bitcast %7 : vector<2xf32> to i64
```

For an odd `%i0` this is byte offset `8 * %i0 - 4`: the upper half of the element before, then the lower half of the right one. If the buffer holds the `i64` values 10, 11, 12, 13 and `%i0` is 1, the input returns 11 and the output returns 11 * 2^32 = 47244640256.

The same happens for the other pairs in which the scalar is two components wide and the vector has four. I ran `f64` with `vector<4xf32>`, `i64` with `vector<4xi32>`, `f32` and `i32` with `vector<4xf16>`, and `i16` with `vector<4xi8>`. The output is right if the scalar is as wide as a component (`f32` with `vector<4xf32>`) or as the whole vector (`i64` with `vector<2xf32>`). A store of such a scalar is rejected with an error.

**In a compiled program.** IREE has this pass in its SPIR-V pipeline; the pass acts if the target environment names WebGPU, Metal, or Vulkan on an Apple device. This function was compiled with the released `iree-compile` 20240410.859 (April 2024) for `--iree-hal-target-backends=vulkan-spirv --iree-vulkan-target-triple=m1-moltenvk-macos`:

```mlir
// %weight and %offset are constants that IREE puts into one buffer; %offset is [1000, 2000, .., 64000].
%r = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]}
    ins(%x, %weight, %offset : tensor<64x8xf32>, tensor<64x8xf32>, tensor<64xi64>) outs(%empty : tensor<64x8xf32>) {
^bb0(%a: f32, %w: f32, %k: i64, %o: f32):
  %f = arith.sitofp %k : i64 to f32
  %m = arith.mulf %a, %w : f32
  %s = arith.addf %m, %f : f32
  linalg.yield %s : f32
} -> tensor<64x8xf32>
```

I ran it on Mesa's software Vulkan device with `%x` = 0, so that each row of the result is its offset (the runtime of that release hides this device, so I changed one letter of the name that it looks for in a copy of `iree-run-module`; the runs with current IREE below used an unchanged runtime):

| compiled for | rows 0 to 3 |
|---|---|
| `m1-moltenvk-macos` (runs the pass) | 1000, **8.58993E+12**, 3000, **1.71799E+13** |
| `rdna2-unknown-linux` (does not run it) | 1000, 2000, 3000, 4000 |
| `llvm-cpu` | 1000, 2000, 3000, 4000 |

8.58993E+12 is 2000 * 2^32. With `f16` weights and `f32` offsets, so without a 64-bit type, every second row is wrong too.

Current IREE (`d7527a5cff72`) writes the same two variables for its Metal target, but it does not run the pass there, because it does not recognize the name of that backend. I therefore ran `--spirv-unify-aliased-resource` of the commit above on the SPIR-V module that this IREE writes for `rdna2`, and let IREE finish the compilation. The program returns the values of the first row of the table. Without the pass it returns the right ones.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `spirv-unify-aliased-resource`, `UnifyAliasedResourcePass`, `spirv unify aliased i64 vector component index`, `UnifyAliasedResource bitwidth`, `aliased resource scalar vector ConvertAccessChain`, `spirv-unify-aliased-resource miscompile` on 2026-12-25; no report of this bug found.
- PR #239584 (open) changes which variable the same pass keeps for WebGPU. It does not change this branch.
- Scalars that are wider than a component were allowed in d9728a9baa49 (D131207), which also added the test.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself. The runs with IREE used the versions named above.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`ConvertAccessChain` divides the index by the number of source scalars in a vector, and uses the remainder as the index of a component:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/SPIRV/Transforms/UnifyAliasedResourcePass.cpp#L396-L406

The remainder counts source scalars. It is a component index only if a scalar is as wide as a component. `ConvertLoad` then reads the right number of components, starting from this index:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/SPIRV/Transforms/UnifyAliasedResourcePass.cpp#L497-L508

`deduceCanonicalResource` lets wider scalars in on purpose; it only asks for a multiple of the width of a component:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/SPIRV/Transforms/UnifyAliasedResourcePass.cpp#L130-L136

**Possible fix direction:**

Multiply the remainder by the size of the scalar divided by the size of a component. I have not tried it. The CHECK lines of the test expect the unscaled index and have to change with it:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/test/Dialect/SPIRV/Transforms/unify-aliased-resource.mlir#L413-L424

</details>
