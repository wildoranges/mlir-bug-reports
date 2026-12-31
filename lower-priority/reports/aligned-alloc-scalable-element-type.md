> Draft, not filed. I do not plan to file it unless someone asks. F452.
> Lower because the option `use-aligned-alloc` is off by default and no pipeline was found that sets it, and because nothing was found that allocates a memref of scalable vectors with `memref.alloc`.

# [fuzzer-found][mlir][memref] finalize-memref-to-llvm with use-aligned-alloc aborts on a memref.alloc of scalable vectors

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`alloc.mlir`:
```mlir
func.func @scalable_alloc(%N : index) -> memref<?xvector<[4]xf32>> {
  %0 = memref.alloc(%N) : memref<?xvector<[4]xf32>>
  return %0 : memref<?xvector<[4]xf32>>
}
```

Command:
```console
$ mlir-opt alloc.mlir --finalize-memref-to-llvm=use-aligned-alloc=1
```

This is the last allocation of `@stdlib_aligned_alloc` in `mlir/test/Conversion/MemRefToLLVM/convert-dynamic-memref-ops.mlir`, with `vector<[4]xf32>` in place of `vector<18xf32>`. I ran the command on the commit above.

## Expected behaviour

The allocation is lowered to a call of `aligned_alloc`, as it is for `vector<4xf32>`. Without the option the same input is lowered to a call of `malloc`, and the size is computed at run time from `vector<[4]xf32>`.

## Actual behaviour

```
LLVM ERROR: cannot implicitly convert a scalable size to a fixed-width size in `TypeSize::operator ScalarTy()`
```

An explicit alignment does not help. `memref.alloc(%N) alignment = 64 : memref<?xvector<[4]xf32>>` gives the same error.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `getMemRefEltSizeInBytes`, `alignedAllocationGetAlignment`, `AlignedAllocOpLowering`, `"use-aligned-alloc" scalable`, `memref.alloc scalable vector element aligned`, `"cannot implicitly convert a scalable size" mlir`, `finalize-memref-to-llvm scalable vector` on 2026-12-28; no report of this bug found.
- #209065 (closed) has the same error message. It comes from `mem2reg` on an `llvm.alloca`, not from this pass.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`getMemRefEltSizeInBytes` returns `unsigned`, and the size of the element type is converted to it implicitly. For a scalable vector that is a fatal error:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/MemRefToLLVM/MemRefToLLVM.cpp#L110-L126

`AlignedAllocOpLowering` calls it in two places: to choose the alignment when the op has none, and to see whether the size of the memref is a multiple of the alignment. The second call is the one that fails with an explicit alignment:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/MemRefToLLVM/MemRefToLLVM.cpp#L309-L336

**Possible fix direction (not tried):**

Use the known minimum size for both. The real size is `vscale` times the minimum, so if the minimum is a multiple of the alignment, the real size is one too. If it is not, the existing code rounds the size up at run time.

</details>
