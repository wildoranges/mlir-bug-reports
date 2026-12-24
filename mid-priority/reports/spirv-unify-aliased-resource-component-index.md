> **Draft note (delete before filing).** F330, mid priority. Not filed. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: a silently wrong address in a pass that IREE runs (for Metal, WebGPU, and Vulkan on Apple; read from its source, not run). But nothing was found that produces an access chain to a vector component before this pass, and the wrong address was read from the output, not observed on a device. An upstream test of this pass has such an access chain, with two variables of the same type.
> Same file as F159 and F160, other causes.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][spirv] spirv-unify-aliased-resource scales the component index instead of the array index of an access chain (reads the wrong address)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`alias.mlir` binds an array of `vector<2xf32>` and an array of `vector<4xf32>` to the same place and reads component 1 of element `%i` of the second one:
```mlir
spirv.module Logical GLSL450 {
  spirv.GlobalVariable @v2 bind(0, 1) {aliased} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<2xf32>, stride=8> [0])>, StorageBuffer>
  spirv.GlobalVariable @v4 bind(0, 1) {aliased} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xf32>, stride=16> [0])>, StorageBuffer>
  spirv.func @load(%i: i32) -> f32 "None" {
    %c0 = spirv.Constant 0 : i32
    %c1 = spirv.Constant 1 : i32
    %addr = spirv.mlir.addressof @v4 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xf32>, stride=16> [0])>, StorageBuffer>
    %ptr = spirv.AccessChain %addr[%c0, %i, %c1] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xf32>, stride=16> [0])>, StorageBuffer>, i32, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
    %val = spirv.Load "StorageBuffer" %ptr : f32
    spirv.ReturnValue %val : f32
  }
}
```

Command:
```console
$ mlir-opt alias.mlir --spirv-unify-aliased-resource --canonicalize
```

It is reduced from `@multiple_aliases` of `mlir/test/Dialect/SPIRV/Transforms/unify-aliased-resource.mlir`, which has an access chain with a component index; I changed the type of the variable that is kept from `vector<4xf32>` to `vector<2xf32>` and the component index from 0 to 1. I ran the command on the commit above.

## Expected behaviour

The pass keeps `@v2`. Element `%i` of the old array is at `2 * %i` in the new one, so the access chain becomes `[0, 2 * %i, 1]`, byte offset `16 * %i + 4`.

## Actual behaviour

The pass succeeds, and the access chain is

```mlir
%0 = spirv.AccessChain %v2_addr[%cst0_i32, %arg0, %cst2_i32] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<2xf32>, stride=8> [0])>, StorageBuffer>, i32, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
```

The array index is unchanged, so the element is at `8 * %i`. The component index was multiplied by 2 instead; 2 is out of bounds for `vector<2xf32>`. With component 0 in the input, the result is `[0, %i, 0]`: in bounds, but the wrong element for every `%i` except 0.

An access chain that ends at the array element (`[0, %i]`, loading the whole vector) is converted correctly.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `UnifyAliasedResourcePass`, `spirv-unify-aliased-resource`, `spirv unify aliased AccessChain index` on 2026-12-23; no report of this bug found.
- PR #239584 (open) prefers a scalar variable for WebGPU and changes this pass. I read its diff: it still multiplies only the last index, and it lets the case of a vector source and a scalar destination take the same branch.
- PR #232185 and PR #241722 (both merged) are about other accesses in this pass.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

If the elements of the old array are larger, the pattern multiplies the last index by the ratio of the sizes, with the comment "We only need to scale the last index":

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/SPIRV/Transforms/UnifyAliasedResourcePass.cpp#L410-L437

That is right only if the last index is the one of the array. In an access chain to a component, it is the one before the last. Nothing in the pass excludes such access chains, and the description of `spirv.AccessChain` allows them.

**Possible fix direction:**

If the access chain ends at a component `c`, multiply the index before the last one and add `c / n`, and use `c % n` as the component index, where `n` is the number of components of the new vector type. As a local experiment I did that for vectors of the same element type. The example then gives `[0, 2 * %i, 1]`, component 3 gives `[0, 2 * %i + 1, 1]`, and the upstream tests in `Dialect/{Arith,Linalg,LLVMIR,MemRef,OpenACC,SPIRV,Tensor,Tosa,Vector}`, `Conversion` and `Target` give the same results as before. Not matching such access chains would be a simpler fix.

</details>
