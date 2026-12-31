> Draft, not filed. F492, high priority.
> High-priority condition 3: the pass gives a wrong result without an error for a separate hand-written sum; the wrong value is plain in the output after the distribution to subgroups, and was not run on a GPU. Besides, `--gpu-lower-to-xevm-pipeline="zebin-chip=pvc binary-format=skip"` (workgroup level and no vector conversion, both the default) fails verification on six unmodified upstream functions and on the broadcast addition.
> Against it: `canonicalize` before the pass hides the bug. `enable-vector-to-xegpu=true` makes `shape_cast.mlir` and `add.mlir` compile; `@shape_cast_collapse_replicated_uneven` then hits a different assertion later in the pipeline. The upstream test that has the functions runs only the layout propagation.
> The same mistake was fixed in `xegpu-sg-to-lane-distribute` by PR #231267, so the fix should be short.

# [fuzzer-found][mlir][xegpu] xegpu-wg-to-sg-distribute folds ops before its patterns run: the constant keeps the workgroup size (invalid IR, wrong reduction result)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`shape_cast.mlir`:
```mlir
gpu.module @test {
  gpu.func @shape_cast_collapse_multi_groups(%dst: memref<8x128xf16>) kernel {
    %cst = arith.constant dense<0.000000e+00> : vector<2x4x8x16xf16>
    %0 = vector.shape_cast %cst : vector<2x4x8x16xf16> to vector<8x128xf16>
    %tdesc = xegpu.create_nd_tdesc %dst : memref<8x128xf16> -> !xegpu.tensor_desc<8x128xf16>
    xegpu.store_nd %0, %tdesc[0, 0] <{layout = #xegpu.layout<sg_layout = [2, 4], sg_data = [4, 32]>}> : vector<8x128xf16>, !xegpu.tensor_desc<8x128xf16>
    gpu.return
  }
}
```

Command:
```console
$ mlir-opt shape_cast.mlir --gpu-lower-to-xevm-pipeline="zebin-chip=pvc binary-format=skip"
```

This is `@shape_cast_collapse_multi_groups` of `mlir/test/Dialect/XeGPU/propagate-layout-subgroup.mlir`, unmodified. Five more functions of that file fail in the same way: `@shape_cast_collapse_innermost`, `@shape_cast_collapse_sg_layout_spill_inward`, `@shape_cast_collapse_replicated`, `@shape_cast_collapse_replicated_uneven` and `@shape_cast_collapse_sg_wraparound`. `--xegpu-wg-to-sg-distribute` alone is enough.

Adding a constant to a loaded tile fails, too:

`add.mlir`:
```mlir
gpu.module @test {
  gpu.func @add_constant(%src: memref<256x128xf32>) {
    %0 = xegpu.create_nd_tdesc %src : memref<256x128xf32> -> !xegpu.tensor_desc<256x128xf32>
    %1 = xegpu.load_nd %0[0, 0] <{layout = #xegpu.layout<sg_layout = [8, 4], sg_data = [32, 32]>}>
        : !xegpu.tensor_desc<256x128xf32> -> vector<256x128xf32>
    %cst = arith.constant 1.0 : f32
    %other = vector.broadcast %cst : f32 to vector<256x128xf32>
    %2 = arith.addf %1, %other : vector<256x128xf32>
    xegpu.store_nd %2, %0[0, 0] <{layout = #xegpu.layout<sg_layout = [8, 4], sg_data = [32, 32]>}>
        : vector<256x128xf32>, !xegpu.tensor_desc<256x128xf32>
    gpu.return
  }
}
```

Command:
```console
$ mlir-opt add.mlir --gpu-lower-to-xevm-pipeline="zebin-chip=pvc binary-format=skip"
```

A reduction gives a wrong result without an error:

`sum.mlir`:
```mlir
gpu.module @test {
  gpu.func @sum(%dst: memref<1xf32>) kernel attributes {known_block_size = array<i32: 512, 1, 1>} {
    %c0 = arith.constant 0 : index
    %one = arith.constant 1.0 : f32
    %zero = arith.constant 0.0 : f32
    %v = vector.broadcast %one : f32 to vector<256x128xf32>
    %s = vector.multi_reduction <add>, %v, %zero [0, 1] : vector<256x128xf32> to f32
    %true = arith.constant true
    xegpu.store %s, %dst[%c0], %true : f32, memref<1xf32>, index, i1
    gpu.return
  }
}
```

Command:
```console
$ mlir-opt sum.mlir --xevm-attach-target="chip=pvc" --xegpu-propagate-layout="layout-kind=subgroup" --xegpu-wg-to-sg-distribute
```

## Expected behaviour

The ops are distributed by the patterns that the pass has for them. The first two programs compile. They do if `canonicalize` runs before the pass. The sum is 256 * 128 = 32768.

## Actual behaviour

```
shape_cast.mlir:6:5: error: 'xegpu.store_nd' op Value shape [8, 128] is not consistent with tensor descriptor '!xegpu.tensor_desc<4x32xf16>'
```

```
add.mlir:8:10: error: 'arith.addf' op requires the same type for all operands and results
add.mlir:8:10: note: see current operation: %22 = "arith.addf"(%19, %21) <{fastmath = #arith.fastmath<none>}> : (vector<32x32xf32>, vector<256x128xf32>) -> vector<32x32xf32>
```

For `sum.mlir` the exit code is 0. The only message is a warning at the scalar store (`Not propagating, non-vector payload supplied.`), which the run with the dense constant gives, too. Each subgroup adds up the whole vector, and not its part of it (excerpt of the output):

```mlir
%cst_1 = arith.constant dense<1.000000e+00> : vector<256x128xf32>
%0 = vector.multi_reduction <add>, %cst_1, %cst_2 [0, 1] : vector<256x128xf32> to f32
...
%2 = xegpu.create_mem_desc %alloca : memref<128xi8, 3> -> !xegpu.mem_desc<32x1xf32>
...
%10 = vector.multi_reduction <add>, %9, %cst_21 [0, 1] : vector<32x1xf32> to f32
```

The kernel has 512 work-items and PVC has 16 per subgroup, so there are 32 subgroups. Subgroup `s` stores its first sum, 256 * 128 = 32768, into row `(s % 32) % 32 = s` of the shared memory. After the barrier every subgroup loads all 32 rows, starting at row `((s % 32) * 32) % 32 = 0`, and adds them up from zero: the value that is stored is 32 * 32768 = 1048576. With `arith.constant dense<1.0> : vector<256x128xf32>` in the input instead of the broadcast, each subgroup reduces a `vector<8x128xf32>`, and the value is 32 * 1024 = 32768.

I worked these values out from the output; I did not run the code on a GPU. The whole pipeline, with the options above, also succeeds on `sum.mlir`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the high-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/high-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `WgToSgVectorBroadcastOp`, `xegpu wg-to-sg foldingMode`, `xegpu DialectConversionFoldingMode AfterPatterns`, `xegpu-wg-to-sg-distribute splat constant broadcast`, `xegpu wg-to-sg fold arith.constant without layout`, `WgToSgArithConstantOp` on 2026-12-28; no report of this bug found.
- PR #231267 (merged 2026-10-16) fixed this for `xegpu-sg-to-lane-distribute`: "A fold builds new ops that do not carry the temporary layout attribute. The pass treats an `arith.constant` with no layout as legal, so the folded op is never distributed." It does not mention `xegpu-wg-to-sg-distribute`.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observations:**

The pass calls the conversion driver without a configuration:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/Transforms/XeGPUWgToSgDistribute.cpp#L1695-L1700

The default folding mode is `BeforePatterns`, so the driver tries to fold an illegal op before it tries the patterns. The fold of `vector.shape_cast` or `vector.broadcast` creates an `arith.constant`. The new op has no layout attribute, and the pass treats an `arith.constant` without a layout as legal:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/Transforms/XeGPUWgToSgDistribute.cpp#L1592-L1594

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/Transforms/XeGPUWgToSgDistribute.cpp#L1626-L1635

For `add.mlir` the pattern for `vector.broadcast` never runs. If the scalar is a function argument, it runs, and the program compiles.

`xegpu-sg-to-lane-distribute` since PR #231267:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/Transforms/XeGPUSgToLaneDistribute.cpp#L2746-L2751

**Possible fix direction (not tried):**

Set `foldingMode = DialectConversionFoldingMode::AfterPatterns` in this pass, too.

</details>
