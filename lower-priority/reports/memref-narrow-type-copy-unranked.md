> Draft, not filed. I do not plan to file it unless someone asks. F363.
> Lower because upstream only the test pass reaches it, and the result is an error where another error would be right, not a wrong value. No real program was found that copies between a ranked and an unranked memref of a narrow type; when the unranked memref comes from a `memref.cast`, the pass already refuses the cast. IREE runs these patterns in a real pass (`iree-codegen-emulate-narrow-type`), and the inputs below fail there in the same way.

# [fuzzer-found][mlir][memref] Narrow type emulation creates an invalid memref.copy when one side is unranked

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`to-unranked.mlir`:
```mlir
func.func @memref_copy_i4(%arg0: memref<32x128xi4, 1>, %arg1: memref<*xi4>) {
  memref.copy %arg0, %arg1 : memref<32x128xi4, 1> to memref<*xi4>
  return
}
```

`from-unranked.mlir`:
```mlir
func.func @memref_copy_i4(%arg0: memref<*xi4>, %arg1: memref<32x128xi4>) {
  memref.copy %arg0, %arg1 : memref<*xi4> to memref<32x128xi4>
  return
}
```

Commands:
```console
$ mlir-opt to-unranked.mlir --test-emulate-narrow-int=memref-load-bitwidth=8
$ mlir-opt from-unranked.mlir --test-emulate-narrow-int=memref-load-bitwidth=8
```

The function is `@memref_copy_i4` of `mlir/test/Dialect/MemRef/emulate-narrow-type.mlir`; I only changed the type of one side to `memref<*xi4>`. The copy is defined when that side has the shape 32x128 at run time. I ran the commands on the commit above.

## Expected behaviour

The pattern does not match, and the pass reports that it cannot legalize the copy, as it does for a copy between two different layouts (`failed to legalize operation 'memref.copy' that was explicitly marked illegal`).

## Actual behaviour

```
to-unranked.mlir:2:3: error: 'memref.copy' op requires the same element type for all operands
from-unranked.mlir:2:3: error: 'memref.copy' op requires the same element type for all operands
```

The ranked side has become `i8`, the unranked side is still `i4`. With `--verify-each=false` the pass succeeds and leaves this copy behind for the first input:

```mlir
    "memref.copy"(%arg0, %arg1) : (memref<2048xi8, 1>, memref<*xi4>) -> ()
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `memref.copy unranked narrow type`, `memref-emulate narrow type memref.copy`, `ConvertMemRefCopy`, `memref.copy emulation with distinct layouts` on 2026-12-25; no report of this bug found.
- The pattern was added in PR #102228. Its description says that a copy that changes the layout is not supported; it does not mention unranked memrefs.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`ConvertMemRefCopy` refuses copies between different layouts, but it only looks at the layouts when both sides are ranked. Otherwise it rebuilds the copy with the converted operands:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/MemRef/Transforms/EmulateNarrowType.cpp#L291-L302

The type conversion only covers `MemRefType`, so an unranked memref keeps its element type:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/MemRef/Transforms/EmulateNarrowType.cpp#L764-L775

**Possible fix direction:**

Fail to match when one of the two types is not a `MemRefType`. I have not tried it.

</details>
