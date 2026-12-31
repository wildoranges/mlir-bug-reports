> **Draft note (delete before filing).** Draft, not filed. F038, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: lowering `memref.distinct_objects` on two disjoint subviews of one allocation produces a silent miscompile at `-O2` confirmed by execution (`2` at `-O0`, `1` at `-O2`, `2` again with `-basic-aa-separate-storage=false`). The input is hand-written; nothing in MLIR, Flang, IREE, onnx-mlir, or torch-mlir currently creates `memref.distinct_objects`. Also note the spec vs. lowering design question: upstream may choose either to weaken the LLVM lowering or to tighten `memref.distinct_objects`'s documentation to require distinct underlying allocations.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][MemRefToLLVM] DistinctObjectsOpLowering emits separate_storage on subviews of one allocation, miscompiling under LLVM -O2

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`distinct-objects-subview.mlir`:
```mlir
func.func @f(%buf: memref<8xi32>, %i: index, %j: index) -> i32 attributes {passthrough = ["noinline"]} {
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %s0 = memref.subview %buf[0][4][1] : memref<8xi32> to memref<4xi32, strided<[1]>>
  %s1 = memref.subview %buf[4][4][1] : memref<8xi32> to memref<4xi32, strided<[1], offset: 4>>
  %p, %q = memref.distinct_objects %s0, %s1 : memref<4xi32, strided<[1]>>, memref<4xi32, strided<[1], offset: 4>>
  memref.store %c1, %p[%i] : memref<4xi32, strided<[1]>>
  memref.store %c2, %p[%j] : memref<4xi32, strided<[1]>>
  %v = memref.load %p[%i] : memref<4xi32, strided<[1]>>
  return %v : i32
}

func.func @main() {
  %buf = memref.alloc() : memref<8xi32>
  %c0 = arith.constant 0 : index
  %r = func.call @f(%buf, %c0, %c0) : (memref<8xi32>, index, index) -> i32
  vector.print %r : i32
  memref.dealloc %buf : memref<8xi32>
  return
}
```

Commands (`$LLVM_BUILD` is the LLVM/MLIR build directory):
```console
$ mlir-opt distinct-objects-subview.mlir \
    --expand-strided-metadata --finalize-memref-to-llvm --lower-affine \
    --convert-vector-to-llvm --convert-func-to-llvm --convert-arith-to-llvm \
    --convert-index-to-llvm --reconcile-unrealized-casts > lowered.mlir
$ mlir-runner lowered.mlir -e main -entry-point-result=void -O0 \
    -shared-libs=$LLVM_BUILD/lib/libmlir_runner_utils.so,$LLVM_BUILD/lib/libmlir_c_runner_utils.so
$ mlir-runner lowered.mlir -e main -entry-point-result=void -O2 \
    -shared-libs=$LLVM_BUILD/lib/libmlir_runner_utils.so,$LLVM_BUILD/lib/libmlir_c_runner_utils.so
$ mlir-runner lowered.mlir -e main -entry-point-result=void -O2 -basic-aa-separate-storage=false \
    -shared-libs=$LLVM_BUILD/lib/libmlir_runner_utils.so,$LLVM_BUILD/lib/libmlir_c_runner_utils.so
```

This reproducer is hand-written; no upstream MLIR pass or downstream compiler checked (Flang, IREE, onnx-mlir, torch-mlir) currently creates `memref.distinct_objects`.

## Expected behaviour

Per the `memref.distinct_objects` documentation (`MemRefOps.td`), the operation asserts that accesses to different memrefs in its operand list will never alias with each other. Here `%s0` and `%s1` are disjoint subviews (`[0..4)` and `[4..8)`) of `%buf`, and `%q` is not even accessed. In `@f(%buf, 0, 0)`, storing `1` to `%p[0]`, storing `2` to `%p[0]`, and loading `%p[0]` should print `2` at both `-O0` and `-O2`.

(Alternatively, if `memref.distinct_objects` is intended to require distinct underlying allocations rather than non-aliasing views, the operation description should state that explicitly.)

## Actual behaviour

The lowered MLIR LLVM dialect contains:
```mlir
llvm.intr.assume %6 ["separate_storage"(%9, %11 : !llvm.ptr, !llvm.ptr)] : i1
```

Translated with `mlir-translate --mlir-to-llvmir`, this becomes a `separate_storage` assumption on two pointers derived from the same base pointer `%13`/`%14`:
```llvm
  %13 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %12, 1
  %14 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %12, 1
  %15 = getelementptr i8, ptr %14, i64 16
  call void @llvm.assume(i1 true) [ "separate_storage"(ptr %13, ptr %15) ]
```

Because LLVM's `separate_storage` assumption applies to the underlying allocated objects (`getUnderlyingObject`), BasicAA concludes that `%buf` does not alias itself and forwards the first store (`1`) to the load across the second store (`2`):

- `mlir-runner -O0`: prints `2`
- `mlir-runner -O2`: prints `1`
- `mlir-runner -O2 -basic-aa-separate-storage=false`: prints `2`

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `"DistinctObjectsOpLowering"`, `"distinct_objects" separate_storage`, `"separate_storage" subview` on 2026-12-29; no report of this bug found.
- PR #156913 (merged 2025-09-04) introduced `memref.distinct_objects`.
- Open PR #160512 adds a pass to infer LLVM alias scope attributes from `memref.distinct_objects`, but still emits `separate_storage` in `DistinctObjectsOpLowering`.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`memref.distinct_objects` is documented as promising that accesses to different memrefs in the list will never alias with each other (which holds for disjoint subviews of one buffer):

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/MemRef/IR/MemRefOps.td#L191-L215

`DistinctObjectsOpLowering` unconditionally lowers every pair of operands to `llvm.intr.assume ... ["separate_storage"(ptr1, ptr2)]`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/MemRefToLLVM/MemRefToLLVM.cpp#L490-L533

In LLVM, `BasicAAResult` strips pointer offsets with `getUnderlyingObject` on both operands of a `separate_storage` assume bundle:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/llvm/lib/Analysis/BasicAliasAnalysis.cpp#L1652-L1666

When both operands are subviews of the same allocation `%buf`, `HintO1` and `HintO2` are both `%buf`, causing BasicAA to answer `NoAlias` for any two accesses to `%buf` (including accesses through the same result `%p`).

**Possible fix direction (not tried):**

Either replace the `separate_storage` lowering with LLVM alias scope metadata (`!alias.scope` / `!noalias`, which encodes non-aliasing between accesses to different results without claiming distinct underlying allocations) — or emit `separate_storage` only when the operands are known to be distinct allocations — or, if `memref.distinct_objects` is intended to mean distinct underlying allocations, document that stricter requirement explicitly in `MemRefOps.td`.

</details>
