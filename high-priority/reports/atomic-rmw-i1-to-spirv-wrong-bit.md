> **Draft, not filed.** F364, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High because of condition 3 alone: `convert-memref-to-spirv` is a production conversion (`convert-gpu-to-spirv` and IREE's `iree-convert-to-spirv` use the same patterns), and the wrong result was shown by execution.
> Against it: no producer was found. Nothing upstream or in IREE was seen to write `memref.atomic_rmw` on `i1` ahead of SPIR-V. If that weighs more, this belongs on the mid-priority list. Nothing was run on a GPU: the SPIR-V was converted to LLVM and run on the CPU.

# [fuzzer-found][mlir][SPIR-V][memref] convert-memref-to-spirv updates the wrong bit for memref.atomic_rmw ori/andi on i1 (loads and stores use 8 bits per element, the atomic op 1)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`clear.mlir` sets element 1 of a boolean buffer, clears it atomically and returns it:
```mlir
module attributes {spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Shader], []>, #spirv.resource_limits<>>} {
  func.func @main() -> i32 {
    %c1 = arith.constant 1 : index
    %true = arith.constant true
    %false = arith.constant false
    %m = memref.alloc() : memref<16xi1, #spirv.storage_class<Workgroup>>
    memref.store %true, %m[%c1] : memref<16xi1, #spirv.storage_class<Workgroup>>
    %old = memref.atomic_rmw andi %false, %m[%c1] : (i1, memref<16xi1, #spirv.storage_class<Workgroup>>) -> i1
    %new = memref.load %m[%c1] : memref<16xi1, #spirv.storage_class<Workgroup>>
    %r = arith.extui %new : i1 to i32
    return %r : i32
  }
}
```

Command, which lowers the SPIR-V to LLVM to run it on the CPU:
```console
$ mlir-opt clear.mlir --convert-memref-to-spirv --convert-arith-to-spirv --convert-func-to-spirv --convert-spirv-to-llvm --reconcile-unrealized-casts | mlir-runner -e main -entry-point-result=i32
```

`atomic.mlir` shows the conversion alone. It is `@atomic_andi_i8_storage_buffer` of `mlir/test/Conversion/MemRefToSPIRV/atomic.mlir` with `i1` instead of `i8`:
```mlir
module attributes {spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Shader], []>, #spirv.resource_limits<>>} {
  func.func @atomic_andi_i1_storage_buffer(%value: i1, %memref: memref<16xi1, #spirv.storage_class<StorageBuffer>>, %i0: index) -> i1 {
    %0 = memref.atomic_rmw "andi" %value, %memref[%i0] : (i1, memref<16xi1, #spirv.storage_class<StorageBuffer>>) -> i1
    return %0: i1
  }
}
```

```console
$ mlir-opt atomic.mlir --convert-memref-to-spirv --cse
```

I ran the commands on the commit above.

## Expected behaviour

The program prints `0`. It does if the atomic op is replaced by `memref.load`, `arith.andi` and `memref.store`.

## Actual behaviour

It prints `1`: the element is still set.

In the output for `atomic.mlir`, the buffer is an array of 4 `i32`, and the op looks for element `%i0` at bit `%i0 % 32` of word `%i0 / 32`:

```mlir
    %1 = builtin.unrealized_conversion_cast %arg1 : memref<16xi1, #spirv.storage_class<StorageBuffer>> to !spirv.ptr<!spirv.struct<(!spirv.array<4 x i32, stride=4> [0])>, StorageBuffer>
    %cst0_i32 = spirv.Constant 0 : i32
    %cst32_i32 = spirv.Constant 32 : i32
    %2 = spirv.UMod %0, %cst32_i32 : i32
    %3 = spirv.SDiv %0, %cst32_i32 : i32
```

`memref.load` and `memref.store` of the same buffer use byte `%i0 % 4` of word `%i0 / 4`, 8 bits per boolean. So in `clear.mlir` byte 1 of word 0 is `0x01` after the store. The atomic op ANDs the word with `0xfffffffd`, which clears bit 1 and leaves bit 8 set. `--convert-gpu-to-spirv` writes the same code for this op in a `gpu.func`.

`ori` has the same problem, and it can change another element: with `ori %true` on element 8, bit 8 of word 0 is set, which makes element 1 true and leaves element 8 false. Only for index 0 is the bit that it selects the right one. For `i8`, the conversion is right.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `memref.atomic_rmw i1 spirv`, `bool-num-bits atomic`, `convert-memref-to-spirv atomic_rmw`, `AtomicRMWOpPattern` on 2026-12-25; no report of this bug found.
- The lowering for elements narrower than the storage type was added in PR #179831.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`AtomicRMWOpPattern` takes the width of the element type, which is 1 for `i1`, and computes the index, the shift and the mask from it:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/MemRefToSPIRV/MemRefToSPIRV.cpp#L507-L524

The patterns for `memref.load` and `memref.store` use the option `boolNumBits` (8) for `i1`:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/MemRefToSPIRV/MemRefToSPIRV.cpp#L759-L762

The type converter uses it for the size of the buffer as well:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/SPIRV/Transforms/SPIRVConversion.cpp#L543-L547

If the target can store 8-bit integers (`Int8` and `StorageBuffer8BitAccess`), each boolean is an `i8` of its own, and the atomic op still computes `%i0 / 8` and `%i0 % 8`.

**Possible fix direction (not tried):**

Use `boolNumBits` here too. With 8-bit storage the widths are then equal, and the branch that emits the atomic op directly would have to convert the `i1` operand and result.

</details>
