> **Draft note (delete before filing).** Draft, not filed. F644, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: registered production pass `--spirv-unify-aliased-resource` (also run by IREE's SPIR-V pipeline for WebGPU/Metal/Apple Vulkan) silently drops the `Volatile` memory access operand on `spirv.Load` while preserving it on `spirv.Store` in the same run (contrary to SPIR-V 1.6 rev 9 §3.2.25 and PR #232185's store handling). Note: this report does NOT claim wrong computed values—only the missing `Volatile` constraint; no downstream optimization was shown to miscompile it, and no producer was found emitting `Volatile` `spirv.Load`.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][spirv] spirv-unify-aliased-resource drops Volatile (and other memory access attributes) on spirv.Load

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`volatile.mlir`:
```mlir
spirv.module Logical GLSL450 {
  spirv.GlobalVariable @var01s bind(0, 1) {aliased} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
  spirv.GlobalVariable @var01v bind(0, 1) {aliased} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xf32>, stride=16> [0])>, StorageBuffer>

  spirv.func @load_store_scalar(%index: i32) -> f32 "None" {
    %c0 = spirv.Constant 0 : i32
    %addr = spirv.mlir.addressof @var01s : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
    %ac = spirv.AccessChain %addr[%c0, %index] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
    %value = spirv.Load "StorageBuffer" %ac ["Volatile"] : f32
    spirv.Store "StorageBuffer" %ac, %value ["Volatile"] : f32
    spirv.ReturnValue %value : f32
  }
}
```

Command:
```console
$ mlir-opt volatile.mlir --spirv-unify-aliased-resource
```

This is `@load_store_scalar` from `mlir/test/Dialect/SPIRV/Transforms/unify-aliased-resource.mlir` with only `["Volatile"]` added to both `spirv.Load` and `spirv.Store`.

Caveats:
- **This is not a wrong-value demonstration**: the rewritten address, value, access count, and order are all intact—only the `Volatile` memory access operand is dropped from `spirv.Load`.
- No downstream pass or driver miscompilation was demonstrated: running `--spirv-unify-aliased-resource --canonicalize --cse` still retains the load.
- No upstream MLIR conversion or IREE pass was found that produces a `spirv.Load` with `["Volatile"]` (by source inspection, it can arise from SPIR-V binary deserialization or hand-written IR).
- Only tested standalone on `mlir-opt`.

## Expected behaviour

Per SPIR-V 1.6 rev 9, Section 3.2.25 (Memory Operands), `Volatile` specifies for both loads and stores: *"This access cannot be eliminated, duplicated, or combined with other accesses."* The `spirv.Load` op documentation (`SPIRVMemoryOps.td:271-273`) specifies that omitting the memory operand is equivalent to `None`.

`spirv-unify-aliased-resource` already preserves `memory_access`, `alignment`, and discardable attributes when rewriting `spirv.Store` (including in `@store_wide_aligned` in `unify-aliased-resource.mlir`, which tests preserving `["Volatile|Aligned", 16]` across split stores). It should likewise preserve `["Volatile"]` (and alignment / other memory access attributes) when rewriting `spirv.Load`:
```mlir
%3 = spirv.Load "StorageBuffer" %2 ["Volatile"] : f32
spirv.Store "StorageBuffer" %2, %3 ["Volatile"] : f32
```

## Actual behaviour

`mlir-opt volatile.mlir --spirv-unify-aliased-resource` exits 0 with no diagnostics and drops `["Volatile"]` from `spirv.Load` while preserving it on `spirv.Store` (and without adding a `Volatile` decoration to `@var01v`):
```mlir
module {
  spirv.module Logical GLSL450 {
    spirv.GlobalVariable @var01v bind(0, 1) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xf32>, stride=16> [0])>, StorageBuffer>
    spirv.func @load_store_scalar(%arg0: i32) -> f32 "None" {
      %cst0_i32 = spirv.Constant 0 : i32
      %var01v_addr = spirv.mlir.addressof @var01v : !spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xf32>, stride=16> [0])>, StorageBuffer>
      %cst4_i32 = spirv.Constant 4 : i32
      %0 = spirv.SDiv %arg0, %cst4_i32 : i32
      %1 = spirv.SMod %arg0, %cst4_i32 : i32
      %2 = spirv.AccessChain %var01v_addr[%cst0_i32, %0, %1] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xf32>, stride=16> [0])>, StorageBuffer>, i32, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
      %3 = spirv.Load "StorageBuffer" %2 : f32
      spirv.Store "StorageBuffer" %2, %3 ["Volatile"] : f32
      spirv.ReturnValue %3 : f32
    }
  }
}
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Related PRs:
  - PR #232185 (merged 2026-11-06) extended `ConvertStore` for wide stores while explicitly preserving memory-access flags and alignment (tested in `@store_wide_aligned`), without updating `ConvertLoad`.
  - PR #241722 (merged 2026-11-18) modified `ConvertLoad` for equal-width vector bitcasts without forwarding memory-access attributes.
  - PR #239584 (open, opened 2026-11-06) extends load/store splitting for WebGPU aliases; by source inspection, it does not fix the dropped load attributes either.
- Deduplication check: searched `llvm/llvm-project` issues and PRs for `UnifyAliasedResourcePass` and `"spirv-unify-aliased-resource" load`, and checked commits to `mlir/lib/Dialect/SPIRV/Transforms/UnifyAliasedResourcePass.cpp` since 2026-12-12 on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`ConvertLoad::matchAndRewrite` constructs the replacement `spirv.Load` passing only `adaptor.getPtr()`, omitting `loadOp.getMemoryAccessAttr()`, `loadOp.getAlignmentAttr()`, and discardable attributes:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/Transforms/UnifyAliasedResourcePass.cpp#L455-L460

By source inspection (not run), the split-load loop that constructs subsequent component loads has the exact same omission (and would also drop `Nontemporal`, `Aligned`, `NonPrivatePointer`, `MakePointerVisible`, and alignment):

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/Transforms/UnifyAliasedResourcePass.cpp#L498-L508

For comparison, `ConvertStore::matchAndRewrite` in the same file forwards `getMemoryAccessAttr()`, `getAlignmentAttr()` (adjusted via `llvm::commonAlignment` for split stores), and `getDiscardableAttrDictionary()` at all three creation sites:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/Transforms/UnifyAliasedResourcePass.cpp#L599-L602
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/Transforms/UnifyAliasedResourcePass.cpp#L613-L621
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/Transforms/UnifyAliasedResourcePass.cpp#L632-L636

**Possible fix direction (not tried):**

Mirror `ConvertStore`: pass `loadOp.getMemoryAccessAttr()` and `loadOp.getAlignmentAttr()` (computing `llvm::commonAlignment` for offset component loads in the split-load loop) when creating replacement `spirv::LoadOp` ops, and copy `loadOp->getDiscardableAttrDictionary()`.

</details>
