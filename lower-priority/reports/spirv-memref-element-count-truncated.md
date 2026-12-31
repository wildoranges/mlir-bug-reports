> Draft, not filed. I do not plan to file it unless someone asks. F437.
> Lower because it takes a memref of 2^32 elements or more (16 GiB of `i32`). I found no program with such a buffer. A fix for the same truncation of tensors was accepted ([PR #171002](https://github.com/llvm/llvm-project/pull/171002)).

# [fuzzer-found][mlir][spirv] SPIRVTypeConverter truncates the number of elements of a memref to 32 bits (memref<65536x65537xi32> becomes !spirv.array<65536 x i32>)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`memref-65536x65537.mlir`:
```mlir
func.func @memref_32bit_StorageBuffer(%arg0: memref<65536x65537xi32, #spirv.storage_class<StorageBuffer>>) { return }
```

Command:
```console
$ mlir-opt memref-65536x65537.mlir --convert-func-to-spirv
```

## Expected behaviour

The type is not converted, as for a tensor of that size. `@very_large_tensor` in `mlir/test/Conversion/TensorToSPIRV/tensor-ops-to-spirv.mlir` tests that a `tensor<4294967296xi32>` is not lowered, because it cannot fit in a `spirv.array`.

## Actual behaviour

The memref has 65536 × 65537 = 4295032832 = 2^32 + 65536 elements. The array in the output has 65536, and there is no diagnostic (exit code 0):

```mlir
!spirv.ptr<!spirv.struct<(!spirv.array<65536 x i32, stride=4> [0])>, StorageBuffer>
```

A load from the same memref with `--convert-memref-to-spirv=use-64bit-index=true`, on a target with `Int64`, uses the linear index `i * 65537 + j` in an array of 65536 elements, so element `[1, 0]` is already out of bounds:

```mlir
%5 = spirv.AccessChain %2[%cst0_i64, %4] : !spirv.ptr<!spirv.struct<(!spirv.array<65536 x i32, stride=4> [0])>, StorageBuffer>, i64, i64 -> !spirv.ptr<i32, StorageBuffer>
```

With `memref<65536x65536xi32>` the count becomes 0, and the conversion asserts:

```
SPIRVTypes.cpp:239: static ArrayType mlir::spirv::ArrayType::get(Type, unsigned int, unsigned int): Assertion `elementCount && "ArrayType needs at least one element"' failed.
```

`memref<65536x65535xi32>` is converted correctly.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `"ArrayType needs at least one element"`, `"getTypeNumBytes"`, `"convertTensorType" spirv overflow`, `convertMemrefType overflow`, `spirv memref large element count overflow unsigned` and `spirv array memref more than 4294967295 elements` on 2026-12-28; no report for memrefs found.
- #159738 (closed) reported the same truncation for a tensor argument whose number of elements is a multiple of 2^32. PR #171002 (merged 2025-12-08) fixed it in `convertTensorType` and did not change the memref paths.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`ArrayType::get` takes the number of elements as `unsigned`. `convertMemrefType` passes an `int64_t` without a check:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/Transforms/SPIRVConversion.cpp#L788-L790

`convertBoolMemrefType` does the same (L588-L590): `memref<65536x65537xi1>` becomes `!spirv.array<65536 x i8, stride=1>` on a target with `Int8`. `convertSubByteMemrefType` has the same lines (L626-L628); I did not run that one.

`convertTensorType` has the check since PR #171002, but it recovers the number of elements from a byte count that is multiplied up in `int64_t` (L250-L257, L517-L527). A byte count that wraps passes the check: a `dense<1> : tensor<4611686018427387905x1x1xi32>` with `--convert-tensor-to-spirv` gives

```
error: 'spirv.Constant' op result number of elements (1) does not match value number of elements (4611686018427387905)
```

**Possible fix direction (not tried):**

Compute the number of elements from the shape with an overflow check in one helper, and return a null type from all four places when it does not fit in `unsigned`.

</details>
