> **Draft note (delete before filing).** Draft, not filed. F387, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High: the upstream pipeline `--gpu-lower-to-xevm-pipeline` crashes on a small valid kernel at its default workgroup level, before it emits a binary, and the op that breaks it is created by the upstream pass `xegpu-propagate-layout`. What speaks against it: the kernel and its two layouts are hand-written, and offsets that can be recomputed (`vector.step`) do not show it.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][xegpu] xegpu-wg-to-sg-distribute asserts when a vector of index has to be redistributed (gpu-lower-to-xevm-pipeline crashes)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`indexed_copy.mlir`:
```mlir
#a = #xegpu.layout<sg_layout = [16], sg_data = [16]>
#b = #xegpu.layout<sg_layout = [16], sg_data = [8]>
gpu.module @test {
  gpu.func @copy_indexed(%idx: memref<256xi32>, %src: memref<256xf32>, %dst: memref<256xf32>) kernel attributes {known_block_size = array<i32: 256, 1, 1>} {
    %mask = arith.constant dense<true> : vector<256xi1>
    %step = vector.step : vector<256xindex>
    %i = xegpu.load %idx[%step], %mask <{layout = #a}> : memref<256xi32>, vector<256xindex>, vector<256xi1> -> vector<256xi32>
    %off = arith.index_cast %i : vector<256xi32> to vector<256xindex>
    %v = xegpu.load %src[%off], %mask <{layout = #a}> : memref<256xf32>, vector<256xindex>, vector<256xi1> -> vector<256xf32>
    xegpu.store %v, %dst[%off], %mask <{layout = #b}> : vector<256xf32>, memref<256xf32>, vector<256xindex>, vector<256xi1>
    gpu.return
  }
}
```

Command:
```console
$ mlir-opt indexed_copy.mlir --gpu-lower-to-xevm-pipeline="xegpu-op-level=workgroup binary-format=skip"
```

The kernel copies 256 elements through an index buffer (`dst[idx[i]] = src[idx[i]]`). The load and the store have different layouts: 16 subgroups with one block of 16 elements each, or with two blocks of 8. With the default options of the pipeline the assertion is the same. I ran the commands on the commit above.

A test for the pass alone is `@convert_layout_slices_on_different_dims` of `mlir/test/Dialect/XeGPU/xegpu-wg-to-sg.mlir` with `vector<32x64xindex>` instead of `vector<32x64xf32>` and `--xegpu-wg-to-sg-distribute`.

## Expected behaviour

The offsets are redistributed like the values. With `binary-format=skip`, the kernel passes the pipeline if both layouts are the same. It also passes if the offsets are a `vector.step`, so that only the `f32` values are redistributed.

`xegpu.convert_layout` lists `Index` among its element types, and the description of the option `index-bitwidth` of `xegpu-propagate-layout` says: "Vectors of `index` type should also be distributable".

## Actual behaviour

```
Types.cpp:125: unsigned int mlir::Type::getIntOrFloatBitWidth() const: Assertion `isIntOrFloat() && "only integers and floats have a bitwidth"' failed.
```

The stack has `WgToSgConvertLayoutOp::matchAndRewrite`. The input has no `xegpu.convert_layout`. `xegpu-propagate-layout`, which runs before, creates it:

```mlir
%3 = xegpu.convert_layout %2 <{input_layout = #xegpu.layout<sg_layout = [16], sg_data = [16]>, target_layout = #xegpu.layout<sg_layout = [16], sg_data = [8]>}> : vector<256xindex>
```

**The same with masks.** If a mask that is computed from memory is used with two layouts, the same lines compute a buffer of 0 bytes:

`masked_copy.mlir`:
```mlir
#a = #xegpu.layout<sg_layout = [16], sg_data = [16]>
#b = #xegpu.layout<sg_layout = [16], sg_data = [8]>
gpu.module @test {
  gpu.func @copy_masked(%idx: memref<256xi32>, %src: memref<256xf32>, %dst: memref<256xf32>) kernel attributes {known_block_size = array<i32: 256, 1, 1>} {
    %all = arith.constant dense<true> : vector<256xi1>
    %zero = arith.constant dense<0> : vector<256xi32>
    %step = vector.step : vector<256xindex>
    %i = xegpu.load %idx[%step], %all <{layout = #a}> : memref<256xi32>, vector<256xindex>, vector<256xi1> -> vector<256xi32>
    %m = arith.cmpi sgt, %i, %zero : vector<256xi32>
    %v = xegpu.load %src[%step], %m <{layout = #a}> : memref<256xf32>, vector<256xindex>, vector<256xi1> -> vector<256xf32>
    xegpu.store %v, %dst[%step], %m <{layout = #b}> : vector<256xf32>, memref<256xf32>, vector<256xindex>, vector<256xi1>
    gpu.return
  }
}
```

```console
$ mlir-opt masked_copy.mlir --gpu-lower-to-xevm-pipeline="xegpu-op-level=workgroup binary-format=skip"
masked_copy.mlir:11:5: error: 'xegpu.create_mem_desc' op failed to verify that all of {source, mem_desc} have same size in bits
masked_copy.mlir:11:5: note: see current operation: %33 = "xegpu.create_mem_desc"(%32) : (memref<0xi8, 3>) -> !xegpu.mem_desc<256xi1>
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `WgToSgConvertLayoutOp`, `xegpu.convert_layout index`, `xegpu-wg-to-sg-distribute crash`, `xegpu-wg-to-sg-distribute index`, `xegpu getIntOrFloatBitWidth index crash` on 2026-12-25; no report of this bug found.
- PR #184322 (merged 2026-03-11) fixed the same crash in the layout propagation. It did not touch this pass.
- The code was added in PR #178922.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

If the subgroup layouts differ, `WgToSgConvertLayoutOp` moves the data through shared local memory. It computes the size of the buffer from `getIntOrFloatBitWidth()`, which asserts for `index`. For `i1` the division by 8 gives 0:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/XeGPU/Transforms/XeGPUWgToSgDistribute.cpp#L578-L592

`WgToSgMultiDimReductionOp` has the same lines for reductions across subgroups. A `vector.multi_reduction` of `index` elements asserts there; the same reduction of `i64` passes:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/XeGPU/Transforms/XeGPUWgToSgDistribute.cpp#L1200-L1208

**Possible fix direction (not tried):**

A bit width for `index` alone is not enough, because the data of `xegpu.store_matrix` and `xegpu.load_matrix` cannot have `index` elements. Cast `index` to an integer type before the store and back after the load, and extend `i1` to `i8` in the same way.

</details>
