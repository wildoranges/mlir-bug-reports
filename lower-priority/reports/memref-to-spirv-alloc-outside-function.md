> Draft, not filed. I do not plan to file it unless someone asks. F430.
> Lower because nothing was found that writes a workgroup `memref.alloc` outside a function. The best outcome is that the op stays as it is.

# [fuzzer-found][mlir][spirv] convert-memref-to-spirv creates spirv.mlir.addressof outside a function for a module-level memref.alloc (invalid IR)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`alloc.mlir`:
```mlir
module attributes { spirv.target_env = #spirv.target_env<#spirv.vce<v1.0, [Shader], [SPV_KHR_storage_buffer_storage_class]>, #spirv.resource_limits<>> } {
  %0 = memref.alloc() : memref<4x5xf32, #spirv.storage_class<Workgroup>>
}
```

Command:
```console
$ mlir-opt alloc.mlir --convert-memref-to-spirv
```

This is the `memref.alloc` of `@alloc_dealloc_workgroup_mem_shader_f32` in `mlir/test/Conversion/MemRefToSPIRV/alloc.mlir`, taken out of its function.

## Expected behaviour

The pattern does not match, and `memref.alloc` stays as it is. That is what the pass does with the same op in `StorageBuffer` memory, which the pattern does not handle.

## Actual behaviour

```
alloc.mlir:2:8: error: 'spirv.mlir.addressof' op failed to verify that op must appear in a function-like op's block
```

`--convert-scf-to-spirv` has the same patterns and gives the same error.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `"spirv.mlir.addressof" "function-like op's block"`, `AllocOpPattern spirv`, `memref.alloc Workgroup spirv module`, `convert-memref-to-spirv alloc`, `"__workgroup_mem__"`, `MemRefToSPIRV alloc crash`, `"spirv.mlir.addressof" module scope`, `"requires a containing function"`, `convert-memref-to-spirv crash` on 2026-12-28; no report of this bug found.
- PR #212806 (merged 2026-08-05) added the check for an enclosing function to the pattern for `memref.alloca`. It did not change the one for `memref.alloc`.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`AllocOpPattern` creates a `spirv.GlobalVariable` in the nearest symbol table and replaces the op with `spirv.mlir.addressof` in the same place, wherever that is:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/MemRefToSPIRV/MemRefToSPIRV.cpp#L455-L477

`spirv.mlir.addressof` has the trait `InFunctionScope`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/SPIRV/IR/SPIRVStructureOps.td#L29-L32

The pattern for `memref.alloca` returns a match failure if there is no enclosing function:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/MemRefToSPIRV/MemRefToSPIRV.cpp#L418-L421

**Possible fix direction (not tried):**

Before `AllocOpPattern` creates the global variable, check that the place of the op satisfies `InFunctionScope`, and return a match failure otherwise. The search for the function has to stop at a symbol table, as `isNestedInFunctionOpInterface` does. The `getParentOfType` of the `memref.alloca` pattern goes past it: with the module of `alloc.mlir` inside a `func.func`, the error is the same.

</details>
