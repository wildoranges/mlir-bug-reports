> **Draft, not filed.** F453, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High because an upstream pass writes the input: `convert-shard-to-mpi` turns a `shard.all_reduce` on `index` or `bf16` into the `mpi.allreduce` on which `convert-to-llvm` asserts.
> Against it: the `shard` op is an upstream test with another element type; no upstream pipeline chains the two passes; the MPI dialect says that it is under active development; `bf16` has no datatype in the tables of this lowering, so that only a clean failure can be asked for there. If that weighs more, this belongs on the mid-priority list.

# [fuzzer-found][mlir][MPI] convert-to-llvm asserts on MPI communication ops whose element type is index or bf16

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`allreduce.mlir`:
```mlir
module <{dlti = #dlti.map<"MPI:Implementation" = "MPICH">}> {
  func.func @test_allreduce_mpich(%arg0: memref<100xindex>) {
    %comm = mpi.comm_world : !mpi.comm
    mpi.allreduce(%arg0, %arg0, MPI_SUM, %comm) : memref<100xindex>, memref<100xindex>
    return
  }
}
```

Command:
```console
$ mlir-opt allreduce.mlir --convert-to-llvm
```

This is `@test_allreduce_mpich` of `mlir/test/Conversion/MPIToLLVM/mpitollvm.mlir`. I only changed the element type from `f32` to `index`. I ran the commands shown here and below on the commit above.

**How such an op arises.** `convert-shard-to-mpi` keeps the element type of the `shard` op. `shard.mlir` is `@allreduce_memref` of `mlir/test/Conversion/ShardToMPI/convert-shard-to-mpi.mlir` with `bf16` in place of `f32`:
```mlir
module <{dlti = #dlti.map<"MPI:comm_world_rank" = 7>}> {
  shard.grid @grid0(shape = 3x4x5)
  func.func @allreduce_memref(%arg0 : memref<3x4xbf16>) -> memref<3x4xbf16> {
    %0 = shard.all_reduce %arg0 on @grid0 grid_axes = [0, 1] reduction = max : memref<3x4xbf16> -> memref<3x4xbf16>
    return %0 : memref<3x4xbf16>
  }
}
```

```console
$ mlir-opt shard.mlir --convert-shard-to-mpi --convert-linalg-to-loops --convert-scf-to-cf --convert-to-llvm
```

The first pass writes `mpi.allreduce(%alloc, %alloc, MPI_MAX, %newcomm) : memref<3x4xbf16>, memref<3x4xbf16>`, and `convert-to-llvm` asserts at the same place. With `index` it is the same, and with the `f32` of the test the passes succeed.

## Expected behaviour

`index` is converted like the integer that it is lowered to; with `i64` in place of `index`, `allreduce.mlir` is converted. For an element type without an MPI datatype the conversion fails with a diagnostic.

## Actual behaviour

```
MPIToLLVM.cpp:218: virtual Value (anonymous namespace)::MPICHImplTraits::getDataType(const Location, ConversionPatternRewriter &, Type): Assertion `false && "unsupported type"' failed.
```

With `"MPI:Implementation" = "OpenMPI"` the same assertion fails in `OMPIImplTraits::getDataType` (line 346). `mpi.allgather` and `mpi.send` on `memref<100xindex>` assert, too.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `MPIToLLVM`, `MPIToLLVM unsupported type`, `mpi getDataType index`, `mpi.allreduce crash`, `convert-to-llvm mpi assertion`, `MPICHImplTraits`, `OMPIImplTraits`, `convert-shard-to-mpi index element type`, `mpi f16 bf16 datatype lowering` on 2026-12-28; no report of this bug found.
- #250243 (open) is another crash of this lowering, on `mpi.init` and `mpi.finalize` without results.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`getDataType` maps `f32`, `f64` and the integers of 8, 16, 32 and 64 bits to an MPI datatype and asserts on every other type. It returns a `Value`, so it cannot report that a type is not supported:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/MPIToLLVM/MPIToLLVM.cpp#L194-L221

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/MPIToLLVM/MPIToLLVM.cpp#L322-L346

The patterns for `mpi.send`, `mpi.recv`, `mpi.allgather`, `mpi.allreduce` and `mpi.reduce_scatter_block` call it with the element type of the op before the conversion, which is why `index` is not found in the table either. For example:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/MPIToLLVM/MPIToLLVM.cpp#L908

I ran `mpi.send`, `mpi.allgather` and `mpi.allreduce`; the other two I only read.

**Possible fix direction (not tried):**

Let `getDataType` return a `FailureOr<Value>`, and let the patterns fail to match on failure. Convert `index` with the type converter before the look-up.

</details>
