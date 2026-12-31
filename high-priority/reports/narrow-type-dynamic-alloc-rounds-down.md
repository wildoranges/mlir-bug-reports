> **Draft note (delete before filing).** Draft, not filed. F423, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 2: an unmodified upstream test silently gets wrong code. That the size is too small was shown by execution with two buffers of 33 elements. Condition 3 holds too: `iree-codegen-emulate-narrow-type` of IREE writes the same short allocation, which is plain in its output.
> Against it: upstream has these patterns only in test passes, and the pass of IREE was run alone. The CHECK lines of the upstream tests have the rounded-down size, so a fix changes them.

# [fuzzer-found][mlir][memref] Narrow type emulation rounds the size of a dynamic memref.alloc down (the last elements are out of bounds)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`load.mlir`:
```mlir
func.func @memref_load_i4_dynamic(%arg0: index, %arg1 : index, %arg2 : index, %arg3 : index) -> i4 {
  %0 = memref.alloc(%arg0, %arg1) : memref<?x?xi4>
  %1 = memref.load %0[%arg2, %arg3] : memref<?x?xi4>
  return %1 : i4
}
```

Command:
```console
$ mlir-opt load.mlir --test-emulate-narrow-int="memref-load-bitwidth=8" --cse
```

This is `@memref_load_i4_dynamic` of `mlir/test/Dialect/MemRef/emulate-narrow-type.mlir`, unchanged. I ran the command on the commit above.

`overlap.mlir` shows a wrong value. It has two buffers of 33 elements of `i4` each. 5 is stored in the first element of `%a`, 3 in the last element of `%b`, and the first element of `%a` is loaded:
```mlir
func.func @f(%n: index, %last: index) -> i4 {
  %c0 = arith.constant 0 : index
  %five = arith.constant 5 : i4
  %three = arith.constant 3 : i4
  %a = memref.alloca(%n) : memref<?xi4>
  %b = memref.alloca(%n) : memref<?xi4>
  memref.store %five, %a[%c0] : memref<?xi4>
  memref.store %three, %b[%last] : memref<?xi4>
  %r = memref.load %a[%c0] : memref<?xi4>
  return %r : i4
}
func.func @main() {
  %n = arith.constant 33 : index
  %last = arith.constant 32 : index
  %r = call @f(%n, %last) : (index, index) -> i4
  %x = arith.extui %r : i4 to i64
  vector.print %x : i64
  return
}
```

```console
$ LOWER="--lower-affine --convert-scf-to-cf --finalize-memref-to-llvm --convert-vector-to-llvm --convert-func-to-llvm --convert-arith-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts"
$ mlir-opt overlap.mlir $LOWER | mlir-runner -e main -entry-point-result=void -shared-libs=$LIB/libmlir_runner_utils.so,$LIB/libmlir_c_runner_utils.so
5
$ mlir-opt overlap.mlir --test-emulate-narrow-int="memref-load-bitwidth=8 arith-compute-bitwidth=1 disable-atomic-rmw=true" $LOWER | mlir-runner -e main -entry-point-result=void -shared-libs=$LIB/libmlir_runner_utils.so,$LIB/libmlir_c_runner_utils.so
3
```

## Expected behaviour

The number of bytes is rounded up, as it is for a static shape: the same test file expects `memref<5xi4>` to become `memref<3xi8>`. `overlap.mlir` prints 5 with and without the pass, as it does when `%n` is 32 and `%last` is 31.

## Actual behaviour

The number of bytes is rounded down:

```mlir
#map = affine_map<()[s0, s1] -> ((s0 * s1) floordiv 2, s0 floordiv 2)>
#map1 = affine_map<()[s0, s1, s2] -> ((s2 + s0 * s1) floordiv 2)>
...
    %0 = affine.max #map()[%arg1, %arg0]
    %alloc = memref.alloc(%0) : memref<?xi8>
    %1 = affine.apply #map1()[%arg2, %arg1, %arg3]
    %2 = memref.load %alloc[%1] : memref<?xi8>
```

For a 3x3 buffer the size is `max(9 floordiv 2, 3 floordiv 2) = 4`, and the load of `[2, 2]` reads byte `(2 + 2 * 3) floordiv 2 = 4`, which is the fifth one. In `overlap.mlir` 33 elements get 16 bytes, and the store to the last element of `%b` changes `%a`.

`one-shot-bufferize` writes such an allocation for `tensor.empty(%n) : tensor<?xi4>`. IREE runs the same patterns in `iree-codegen-emulate-narrow-type`, and the size is rounded down there, too (checked with IREE `d7527a5cff72`).

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `getLinearizedMemRefOffsetAndSize`, `ConvertMemRefAllocation`, `EmulateNarrowType alloc dynamic size`, `narrow type emulation alloc out of bounds`, `"LinearizedDivKind"`, `"narrow type" alloc size ceil` on 2026-12-28; no report of this bug found.
- PR #196945 added `LinearizedDivKind::Ceil` for the `memref.reinterpret_cast` pattern of the same file. The allocation patterns still use the default.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`ConvertMemRefAllocation` calls `getLinearizedMemRefOffsetAndSize` without the last argument, whose default is `LinearizedDivKind::Floor`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/MemRef/Transforms/EmulateNarrowType.cpp#L235-L252

The comment on the enum says to use `Ceil` when the size has to cover all source elements:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/MemRef/Utils/MemRefUtils.h#L37-L45

The `reinterpret_cast` pattern does that:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/MemRef/Transforms/EmulateNarrowType.cpp#L104-L110

**Possible fix direction (not tried):**

Pass `memref::LinearizedDivKind::Ceil` in `ConvertMemRefAllocation`. The CHECK lines for the dynamic allocations in `emulate-narrow-type.mlir` and `emulate-narrow-type-non-atomic.mlir` have the `floordiv` and would change.

</details>
