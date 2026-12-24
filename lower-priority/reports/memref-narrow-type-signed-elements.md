> Draft, not filed. I do not plan to file it unless someone asks. F320.
> Lower because upstream only the test pass reaches it, the result is an error and not a wrong value, and nothing was found that brings `si4` or `ui4` elements to this point. IREE runs these patterns in a real pass (`iree-codegen-emulate-narrow-type`), and the inputs below fail there in the same way.
> File it apart from [the one for the 64-bit mask](memref-narrow-type-64-bit-mask-is-zero.md): same file, different cause.

# [fuzzer-found][mlir][memref] Narrow type emulation creates invalid arith ops for signed and unsigned elements (si4, ui4)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`store.mlir`:
```mlir
func.func @store(%i: index, %v: si4) {
  %m = memref.alloc() : memref<5xsi4>
  memref.store %v, %m[%i] : memref<5xsi4>
  return
}
```

`load.mlir`:
```mlir
func.func @load(%i: index) -> si4 {
  %m = memref.alloc() : memref<5xsi4>
  %v = memref.load %m[%i] : memref<5xsi4>
  return %v : si4
}
```

Commands:
```console
$ mlir-opt store.mlir --test-emulate-narrow-int=memref-load-bitwidth=8
$ mlir-opt load.mlir --test-emulate-narrow-int=memref-load-bitwidth=8
```

The functions are `@memref_store_i4` and `@memref_load_i4` of `mlir/test/Dialect/MemRef/emulate-narrow-type.mlir`; I only changed `i4` to `si4` and the names. I ran the commands on the commit above.

## Expected behaviour

The accesses are rewritten, as with `i4`, or the pass reports that signed elements are not supported.

## Actual behaviour

```
store.mlir:3:3: error: 'arith.extui' op operand #0 must be signless-fixed-width-integer-like, but got 'si4'
load.mlir:3:8: error: 'arith.shrsi' op operand #0 must be signless-non-zero-bitwidth-integer-like, but got 'si8'
```

`ui4` gives the first error as well. With `--verify-each=false` the pass succeeds and leaves this IR behind for the store:

```mlir
    %0 = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<3xsi8>
    %1 = "arith.extui"(%arg1) : (si4) -> i8
    %13 = "memref.atomic_rmw"(%11, %0, %5) <{kind = 2 : i64}> : (i8, memref<3xsi8>, index) -> i8
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `EmulateNarrowType memref signless`, `memref narrow type emulation unsigned signed`, `getSubByteWriteMask` on 2026-12-23; no report of this bug found.
- #206625 (open) and PR #206692 (open) are about element types that are neither integers nor floats, which assert in the same patterns.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The type converter keeps the signedness of the element, so `memref<5xsi4>` becomes `memref<3xsi8>`:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/MemRef/Transforms/EmulateNarrowType.cpp#L785-L791

The patterns compute with signless types. The store passes the value to `arith.extui` unchanged, because `isInteger()` is true for `si4` too:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/MemRef/Transforms/EmulateNarrowType.cpp#L508-L518

A cast in front of the `arith.extui` alone is not enough: the `memref.atomic_rmw` then still has an `i8` value and a `memref<3xsi8>`.

**Possible fix direction:**

Refuse signed and unsigned elements in the type converter, or always use signless containers and cast where the value enters and leaves. As a local experiment I did the first. The commands then fail with "failed to legalize operation 'memref.alloc'", and the upstream tests in `Dialect/{Arith,Linalg,LLVMIR,MemRef,OpenACC,SPIRV,Tensor,Tosa,Vector}`, `Conversion` and `Target` give the same results as before.

</details>
