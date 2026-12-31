> Draft, not filed. F477, mid priority.
> Mid: `xegpu-wg-to-sg-distribute` is in `--gpu-lower-to-xevm-pipeline`, and the whole pipeline stops here on valid IR. What is missing is the producer: `convert-vector-to-xegpu` leaves the `vector.transfer_read` of the example as it is, but the program itself is hand-written.
> The pass has no way to distribute these operands, so a clean error would be a fix, too. Maintainers may say that this does not make the program compile.
> Do not mix it up with a `vector.broadcast` of a scalar constant, which gives the same message in this pass: there the conversion driver folds the broadcast to a constant without a layout. That is F492, on the high-priority list.

# [fuzzer-found][mlir][xegpu] xegpu-wg-to-sg-distribute creates invalid IR when an operand was not distributed (result of an op without a pattern, function argument)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`read.mlir`:
```mlir
gpu.module @test {
  gpu.func @add_row(%src: memref<256x128xf32>, %row: memref<256xf32>) {
    %c0 = arith.constant 0 : index
    %f0 = arith.constant 0.0 : f32
    %0 = xegpu.create_nd_tdesc %src : memref<256x128xf32> -> !xegpu.tensor_desc<256x128xf32>
    %1 = xegpu.load_nd %0[0, 0] <{layout = #xegpu.layout<sg_layout = [8, 4], sg_data = [32, 32]>}>
        : !xegpu.tensor_desc<256x128xf32> -> vector<256x128xf32>
    %other = vector.transfer_read %row[%c0], %f0 {in_bounds = [true, true], permutation_map = affine_map<(d0) -> (d0, 0)>} : memref<256xf32>, vector<256x128xf32>
    %2 = arith.addf %1, %other : vector<256x128xf32>
    xegpu.store_nd %2, %0[0, 0] <{layout = #xegpu.layout<sg_layout = [8, 4], sg_data = [32, 32]>}>
        : vector<256x128xf32>, !xegpu.tensor_desc<256x128xf32>
    gpu.return
  }
}
```

Command:
```console
$ mlir-opt read.mlir --xegpu-wg-to-sg-distribute
```

`--convert-vector-to-xegpu` does not convert this broadcasting `vector.transfer_read`, so the whole pipeline fails with the same message:

```console
$ mlir-opt read.mlir --gpu-lower-to-xevm-pipeline="xegpu-op-level=workgroup zebin-chip=pvc enable-vector-to-xegpu=true binary-format=skip"
```

A function argument gives the same error:

`argument.mlir`:
```mlir
gpu.module @test {
  gpu.func @add(%src: memref<256x128xf32>, %other: vector<256x128xf32>) {
    %0 = xegpu.create_nd_tdesc %src : memref<256x128xf32> -> !xegpu.tensor_desc<256x128xf32>
    %1 = xegpu.load_nd %0[0, 0] <{layout = #xegpu.layout<sg_layout = [8, 4], sg_data = [32, 32]>}>
        : !xegpu.tensor_desc<256x128xf32> -> vector<256x128xf32>
    %2 = arith.addf %1, %other : vector<256x128xf32>
    xegpu.store_nd %2, %0[0, 0] <{layout = #xegpu.layout<sg_layout = [8, 4], sg_data = [32, 32]>}>
        : vector<256x128xf32>, !xegpu.tensor_desc<256x128xf32>
    gpu.return
  }
}
```

Command:
```console
$ mlir-opt argument.mlir --xegpu-wg-to-sg-distribute
```

## Expected behaviour

An error that names the operand that cannot be distributed. Or the pass takes the part of the vector that belongs to the subgroup.

## Actual behaviour

```
read.mlir:9:10: error: 'arith.addf' op requires the same type for all operands and results
read.mlir:9:10: note: see current operation: %23 = "arith.addf"(%21, %22) <{fastmath = #arith.fastmath<none>}> : (vector<32x32xf32>, vector<256x128xf32>) -> vector<32x32xf32>
```

With a constant instead of the read, the pass succeeds.

`vector.interleave` and `vector.multi_reduction` have the same problem. A function argument as the second operand of `vector.interleave` gives `op failed to verify that all of {lhs, rhs} have same type`. As the accumulator of `vector.multi_reduction` it gives an `arith.addf` of `vector<16xf32>` and `vector<256xf32>`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `xegpu-wg-to-sg-distribute function argument`, `WgToSgElementwiseOp`, `WgToSgMultiDimReductionOp`, `WgToSgVectorInterleaveOp`, `xegpu wg-to-sg operand without layout invalid`, `xegpu wg-to-sg vector.transfer_read` on 2026-12-28; no report of these missing checks found.
- PR #253109 (merged 2026-12-19) describes the same symptom: a `vector.transfer_read` from a column-major memref stays at workgroup size, and this pass then fails on its users. It makes `convert-vector-to-xegpu` lower those reads. The read above has a rank-1 source and still fails on the commit above, and a function argument does not go through a read at all.
- #182999 (fixed) was a crash of this pass on tensors, in another place.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observations:**

The patterns are added without a type converter:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/Transforms/XeGPUWgToSgDistribute.cpp#L1525-L1536

For such patterns the conversion driver passes an operand that nobody replaced as it is:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Transforms/Utils/DialectConversion.cpp#L1562-L1571

The pattern for elementwise ops only compares into how many values each operand was split. That is 1 for both operands here. It does not compare the shapes:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/XeGPU/Transforms/XeGPUWgToSgDistribute.cpp#L455-L474

The pattern for `vector.multi_reduction` (line 1145) combines each local result with `adaptor.getAcc()[0]` without checking its shape. The pattern for `vector.interleave` (line 1444) zips the two operand ranges without comparing their lengths or shapes.

**Possible fix direction (not tried):**

Check in these patterns that every operand has the shape of the subgroup, and fail with a message if not.

</details>
