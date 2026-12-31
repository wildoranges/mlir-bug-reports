> **Draft note (delete before filing).** Draft, not filed. F162, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: wrong section origin offset shown in translated LLVM IR and by `mlir-runner`, but the reproducer is hand-written. Flang emits `omp.map.bounds` with `stride_in_bytes(true)`, which takes the working byte-stride path, so Fortran programs are not affected.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][OpenMP] calculateBoundsOffset ignores element strides for non-array map sections (wrong section origin offset)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`bounds-offset.mlir` represents a column-major `4x5` array of `i32` elements (strides `1` and `4` elements) and maps the `2x2` section starting at element `(0, 1)` (linear element offset `4`, byte offset `16`). An in-module stub for `__tgt_target_data_begin_mapper` prints the element offset `(args[1] - args[0]) / 4`:

```mlir
module attributes {omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  llvm.func @printI64(i64)
  llvm.func @__tgt_target_data_begin_mapper(%loc: !llvm.ptr, %dev: i64, %num: i32, %args_base: !llvm.ptr, %args: !llvm.ptr, %sizes: !llvm.ptr, %types: !llvm.ptr, %names: !llvm.ptr, %mappers: !llvm.ptr) {
    %c8 = llvm.mlir.constant(8 : i64) : i64
    %c4 = llvm.mlir.constant(4 : i64) : i64
    %i0 = llvm.ptrtoint %args : !llvm.ptr to i64
    %i1 = llvm.add %i0, %c8 : i64
    %p0 = llvm.inttoptr %i0 : i64 to !llvm.ptr
    %p1 = llvm.inttoptr %i1 : i64 to !llvm.ptr
    %v0 = llvm.load %p0 : !llvm.ptr -> !llvm.ptr
    %v1 = llvm.load %p1 : !llvm.ptr -> !llvm.ptr
    %b0 = llvm.ptrtoint %v0 : !llvm.ptr to i64
    %b1 = llvm.ptrtoint %v1 : !llvm.ptr to i64
    %d = llvm.sub %b1, %b0 : i64
    %e = llvm.sdiv %d, %c4 : i64
    llvm.call @printI64(%e) : (i64) -> ()
    llvm.return
  }
  llvm.func @main() {
    %c0 = llvm.mlir.constant(0 : i64) : i64
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %c2 = llvm.mlir.constant(2 : i64) : i64
    %c4 = llvm.mlir.constant(4 : i64) : i64
    %c20 = llvm.mlir.constant(20 : i64) : i64
    %arr = llvm.alloca %c20 x i32 : (i64) -> !llvm.ptr
    %b0 = omp.map.bounds lower_bound(%c0 : i64) upper_bound(%c1 : i64) extent(%c2 : i64) stride(%c1 : i64) start_idx(%c1 : i64)
    %b1 = omp.map.bounds lower_bound(%c1 : i64) upper_bound(%c2 : i64) extent(%c2 : i64) stride(%c4 : i64) start_idx(%c1 : i64)
    %base = omp.map.info var_ptr(%arr : !llvm.ptr, i32) map_clauses(to) capture(ByRef) -> !llvm.ptr
    %section = omp.map.info var_ptr(%arr : !llvm.ptr, i32) map_clauses(to) capture(ByRef) bounds(%b0, %b1) -> !llvm.ptr
    omp.target_enter_data map_entries(%base, %section : !llvm.ptr, !llvm.ptr)
    llvm.return
  }
}
```

Commands:
```console
$ mlir-translate bounds-offset.mlir --mlir-to-llvmir
$ mlir-runner bounds-offset.mlir -e main -entry-point-result=void \
    -shared-libs=$LLVM_BUILD/lib/libmlir_c_runner_utils.so,$LLVM_BUILD/lib/libmlir_runner_utils.so
```

This reproducer is hand-written; `mlir-opt bounds-offset.mlir -o /dev/null` verifies cleanly.

## Expected behaviour

With element strides `1` and `4` and lower bounds `0` and `1`, the section origin is at element offset `0 * 1 + 1 * 4 = 4` (`16` bytes from `%arr`), so the GEP is `getelementptr inbounds i8, ptr %1, i64 16` and `mlir-runner` prints `4`.

Control: expressing the exact same layout with byte strides (`stride(%c4 : i64) ... stride_in_bytes(true)` and `stride(%c16 : i64) ... stride_in_bytes(true)`) translates to:

```llvm
%array_offset = getelementptr inbounds i8, ptr %1, i64 16
```

and `mlir-runner` prints `4`.

## Actual behaviour

`mlir-translate --mlir-to-llvmir` computes a byte offset of `8` (element offset `2 = 0 + 2 * 1`, using `extent` of dim 0 instead of `stride` of dim 1):

```llvm
entry:                                            ; preds = %0
  %array_offset = getelementptr inbounds i8, ptr %1, i64 8
```

And `mlir-runner` prints:

```
2
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `calculateBoundsOffset`, and checked commits to `mlir/lib/Target/LLVMIR/Dialect/OpenMP/OpenMPToLLVMIRTranslation.cpp` since 2026-11-16 on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

For a non-array base type, `calculateBoundsOffset` checks `boundOp.getStrideInBytes()` across the bounds:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Target/LLVMIR/Dialect/OpenMP/OpenMPToLLVMIRTranslation.cpp#L8436-L8501

When `isByteOffset` is true (lines 8449–8473), it accumulates `lower_bound[d] * stride[d]`. When `isByteOffset` is false (lines 8474–8500), it never consults `boundOp.getStride()` at all and instead reconstructs the index as `(((... * extent[1]) + lb[1]) * extent[0]) + lb[0]`, multiplying outer lower bounds by the selected section extent rather than the source stride. The resulting offset is then used to build the `array_offset` GEP stored in `mapData.Pointers[i]` (and forwarded to `combinedInfo.Pointers`):

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Target/LLVMIR/Dialect/OpenMP/OpenMPToLLVMIRTranslation.cpp#L9170-L9182

By contrast, `addNonContiguousUpdate` in the same file explicitly honors element strides on non-array base types by scaling `bounds.getStride()` by `elementSize`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Target/LLVMIR/Dialect/OpenMP/OpenMPToLLVMIRTranslation.cpp#L8627-L8632

**Possible fix direction (not tried):**

In the non-array, non-byte-stride branch of `calculateBoundsOffset`, when `omp.map.bounds` supplies an element `stride`, accumulate `lower_bound[d] * stride[d]` in elements (the caller's GEP with `mapData.BaseType[i]` then scales by the element type size) rather than multiplying by `boundOp.getExtent()`. Keep the extent-based fallback only when bounds carry no stride.

</details>
