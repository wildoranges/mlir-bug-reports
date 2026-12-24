> Draft, not filed. I do not plan to file it unless someone asks. F319.
> Lower because only the test pass `--test-emulate-narrow-int` reaches it upstream, and no upstream test uses a 64-bit width. `populateMemRefNarrowTypeEmulationPatterns` is a public function, but the one downstream user that was checked, IREE, always passes 8. The `@main` below is hand-written. For the load, the wrong value was read from the output of the pass, not executed.
> File it apart from [the one for signed elements](memref-narrow-type-signed-elements.md): same file, different cause.

# [fuzzer-found][mlir][memref] Narrow type emulation builds a mask of 0 for 32-bit elements in 64-bit containers (stored values are combined with the old ones)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`store-twice.mlir` stores 7 and then 8 at the same place:
```mlir
func.func @main() {
  %c1 = arith.constant 1 : index
  %seven = arith.constant 7 : i32
  %eight = arith.constant 8 : i32
  %m = memref.alloc() : memref<1048576xi32>
  memref.store %seven, %m[%c1] : memref<1048576xi32>
  memref.store %eight, %m[%c1] : memref<1048576xi32>
  %v = memref.load %m[%c1] : memref<1048576xi32>
  vector.print %v : i32
  return
}
```

Command:
```console
$ mlir-opt store-twice.mlir --test-emulate-narrow-int=memref-load-bitwidth=64 \
    --convert-vector-to-scf --convert-scf-to-cf --convert-vector-to-llvm --expand-strided-metadata --lower-affine \
    --finalize-memref-to-llvm --convert-arith-to-llvm --convert-cf-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts \
  | mlir-runner -e main -entry-point-result=void -O0 -shared-libs=libmlir_c_runner_utils.so,libmlir_runner_utils.so
```

The alloc, the store and the load are those of `@memref_store_i4` and `@memref_load_i4` in `mlir/test/Dialect/MemRef/emulate-narrow-type.mlir`, with `i32` elements. The buffer is large only so that `malloc` returns zeroed pages. I ran the command on the commit above.

## Expected behaviour

It prints 8, as it does without `--test-emulate-narrow-int`.

## Actual behaviour

It prints 15, which is 7 | 8. `disable-atomic-rmw=true` gives 15 as well. The mask that should select the 32 bits of the element is 0, so the old value is never cleared:

```mlir
    %c0_i64 = arith.constant 0 : i64
```

With `i16` elements the mask is 65535 and the program prints 8.

`memref.load` has the same mistake. With `memref-load-bitwidth=64 arith-compute-bitwidth=64`, the loaded value of a `memref<5xi32>` is combined with `0 : i64` by `arith.andi`, so it is always 0. I read this from the output and did not execute it.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `getSubByteWriteMask`, `EmulateNarrowType memref signless`, `narrow type emulation memref mask` on 2026-12-23; no report of this bug found.
- Issue #131528 and its fix are about stores in the vector dialect, in another file.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

Both places compute the mask as `(1 << srcBits) - 1`. `1` is a 32-bit `int`, so the shift is undefined behaviour in C++ when `srcBits` is 32. In this build the result is 0:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/MemRef/Transforms/EmulateNarrowType.cpp#L153-L160

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/MemRef/Transforms/EmulateNarrowType.cpp#L377-L382

The type converter accepts every power of 2 as the width.

**Possible fix direction:**

Use `APInt::getLowBitsSet(dstBits, srcBits)` in both places. As a local experiment I did that. The mask is then 4294967295, the program prints 8, and the upstream tests in `Dialect/{Arith,Linalg,LLVMIR,MemRef,OpenACC,SPIRV,Tensor,Tosa,Vector}`, `Conversion` and `Target` give the same results as before.

</details>
