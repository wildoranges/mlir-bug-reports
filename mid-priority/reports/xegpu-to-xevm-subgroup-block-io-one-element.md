> **Draft note (delete before filing).** Draft, not filed. F619, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: a registered pass (`--convert-xegpu-to-xevm`, part of `--gpu-lower-to-xevm-pipeline`) emits invalid IR on valid `vector<1xf16>` `xegpu.load_matrix`/`store_matrix` ops with `{subgroup_block_io}`. Missing a real producer.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][xegpu] convert-xegpu-to-xevm emits invalid xevm.blockload, vector.bitcast, and xevm.blockstore for 1-element vectors with subgroup_block_io

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

Caveats upfront:
- No real program or full pipeline run was found (`--gpu-lower-to-xevm-pipeline` runs `--convert-xegpu-to-xevm`, not tested end-to-end here). No upstream pass adds `subgroup_block_io` on its own (`xegpu-sg-to-lane-distribute` propagates an existing attribute), and upstream tests all use >= 8 elements before distribution (>= 2 after).
- It fails cleanly during IR verification rather than crashing or silently miscompiling.
- This is not limited to 1-element vectors: by code inspection, the `subgroup_block_io` branch does not validate other unsupported vector lengths (such as 3 or 16 for >8-bit element types) either (not run). Size 1 is notable because `xevm.blockload` and `xevm.blockstore` explicitly support scalar types in place of 1-element vectors (since PR #161708).

`load-store-one.mlir`:
```mlir
gpu.module @test_kernel [#xevm.target<chip = "pvc">] {
gpu.func @load_store_matrix_blocked_subgroupblockio(%arg0: memref<4096xi8, 3>) -> vector<1xf16> {
    %0 = xegpu.create_mem_desc %arg0 : memref<4096xi8, 3> -> !xegpu.mem_desc<32x64xf16, #xegpu.mem_layout<block = [16, 16]>>

    %c16 = arith.constant 16 : index
    %c48 = arith.constant 48 : index

    %1 = xegpu.load_matrix %0[%c16, %c48] <{subgroup_block_io}>: !xegpu.mem_desc<32x64xf16, #xegpu.mem_layout<block = [16, 16]>>, index, index -> vector<1xf16>
    xegpu.store_matrix %1, %0[%c16, %c48] <{subgroup_block_io}>: vector<1xf16>, !xegpu.mem_desc<32x64xf16, #xegpu.mem_layout<block = [16, 16]>>, index, index

    gpu.return %1: vector<1xf16>
}
}
```

`store-one.mlir` (isolating the store):
```mlir
gpu.module @test_kernel [#xevm.target<chip = "pvc">] {
gpu.func @load_store_matrix_blocked_subgroupblockio(%arg0: memref<4096xi8, 3>, %value: vector<1xf16>) -> vector<1xf16> {
    %0 = xegpu.create_mem_desc %arg0 : memref<4096xi8, 3> -> !xegpu.mem_desc<32x64xf16, #xegpu.mem_layout<block = [16, 16]>>

    %c16 = arith.constant 16 : index
    %c48 = arith.constant 48 : index

    xegpu.store_matrix %value, %0[%c16, %c48] <{subgroup_block_io}>: vector<1xf16>, !xegpu.mem_desc<32x64xf16, #xegpu.mem_layout<block = [16, 16]>>, index, index

    gpu.return %value: vector<1xf16>
}
}
```

Commands:
```console
$ mlir-opt load-store-one.mlir --convert-xegpu-to-xevm
$ mlir-opt store-one.mlir --convert-xegpu-to-xevm
```

`load-store-one.mlir` is `@load_store_matrix_blocked_subgroupblockio` from `mlir/test/Conversion/XeGPUToXeVM/loadstore_matrix.mlir`, with only the vector size changed from `8` to `1`. The unmodified `vector<8xf16>` test exits 0, and a `vector<1xi8>` store (where `valOrResVecTy == intVecTy` skips the `vector.bitcast`, passing the scalar `i8` from `adaptor.getData()` directly to `xevm.blockstore`) also exits 0.

## Expected behaviour

For 1-element vectors, `LoadStoreMatrixToXeVMPattern` lowers `subgroup_block_io` loads and stores using scalar integer types (`i16`) with scalar `arith.bitcast`/`llvm.bitcast` (matching PR #161708 and `verify1DBlockArg`, which explicitly accepts scalars), or rejects unsupported vector lengths with a match failure rather than emitting invalid IR.

## Actual behaviour

For `load-store-one.mlir`:
```
load-store-one.mlir:10:10: error: 'xevm.blockload' op vector size must be 2, 4 or 8 for element type > 8 bits
    %1 = xegpu.load_matrix %0[%c16, %c48] <{subgroup_block_io}>: !xegpu.mem_desc<32x64xf16, #xegpu.mem_layout<block = [16, 16]>>, index, index -> vector<1xf16>
         ^
load-store-one.mlir:10:10: note: see current operation: %35 = "xevm.blockload"(%34) : (!llvm.ptr<3>) -> vector<1xi16>
```

For `store-one.mlir`:
```
store-one.mlir:12:5: error: 'vector.bitcast' op operand #0 must be vector of non-zero-bitwidth type values, but got 'f16'
    xegpu.store_matrix %value, %0[%c16, %c48] <{subgroup_block_io}>: vector<1xf16>, !xegpu.mem_desc<32x64xf16, #xegpu.mem_layout<block = [16, 16]>>, index, index
    ^
store-one.mlir:12:5: note: see current operation: %36 = "vector.bitcast"(%0) : (f16) -> vector<1xi16>
```

Running `load-store-one.mlir` with `--verify-each=false` exits 0 and shows all three invalid operations left in the IR (fixing only `vector.bitcast` is not enough, because `xevm.blockstore` also rejects `vector<1xi16>`):
```mlir
%35 = "xevm.blockload"(%34) : (!llvm.ptr<3>) -> vector<1xi16>
%36 = "vector.bitcast"(%35) : (vector<1xi16>) -> vector<1xf16>
%64 = "vector.bitcast"(%37) : (f16) -> vector<1xi16>
"xevm.blockstore"(%63, %64) : (!llvm.ptr<3>, vector<1xi16>) -> ()
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `LoadStoreMatrixToXeVMPattern`, `subgroup_block_io` and checked commits to `XeGPUToXeVM.cpp` on 2026-12-29; no report of this bug found.
- PR #161708 (merged 2025-10-07, "blockload and blockstore ops should use scalar types") removed 1-element vectors from `xevm.blockload`/`xevm.blockstore` verification in favor of scalars.
- PR #210595 (open as of 2026-12-29) modifies `LoadStoreMatrixToXeVMPattern`, but only the non-`subgroup_block_io` path.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

For `LoadMatrixOp`, `LoadStoreMatrixToXeVMPattern` reads the unconverted result type (`vector<1xf16>`). For `StoreMatrixOp`, `adaptor.getData()` has already been converted from `vector<1xf16>` to scalar `f16` by the type converter, and lines 1293–1295 wrap that scalar back into a 1-element `VectorType`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/XeGPUToXeVM/XeGPUToXeVM.cpp#L1283-L1295
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/XeGPUToXeVM/XeGPUToXeVM.cpp#L2368-L2371

The `subgroup_block_io` branch then unconditionally constructs `intVecTy` with `valOrResVecTy.getShape()` (`vector<1xi16>`) and emits `xevm.blockload` (invalid vector size 1), `vector.bitcast` on the scalar `adaptor.getData()` (`f16 -> vector<1xi16>`), and `xevm.blockstore` (invalid vector size 1):

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/XeGPUToXeVM/XeGPUToXeVM.cpp#L1321-L1348

`verify1DBlockArg` accepts scalars and vector sizes `{2, 4, 8}` (or `{2, 4, 8, 16}` for 8-bit elements), rejecting 1-element vectors:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/LLVMIR/IR/XeVMDialect.cpp#L320-L338

**Possible fix direction (not tried):**

When `valOrResVecTy.getNumElements() == 1`, use scalar `intElemTy` for `xevm.blockload`/`xevm.blockstore` and `arith.bitcast`/`llvm.bitcast` for the scalar element conversion (reconciling the result type for loads), and return `notifyMatchFailure` for vector lengths rejected by `verify1DBlockArg`.

</details>
