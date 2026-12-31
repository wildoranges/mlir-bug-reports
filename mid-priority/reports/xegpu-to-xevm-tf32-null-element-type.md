> Draft, not filed. F473, mid priority.
> Mid: `convert-xegpu-to-xevm` is in `--gpu-lower-to-xevm-pipeline`, and the target table lists `tf32` for these operands. What is missing is the producer: `convert-vector-to-xegpu` makes such an `xegpu.dpas` from a `tf32` `vector.contract`, but I found nothing that writes that contraction. The two passes of the second example were put together by hand, and the pipeline was not seen to make the one-dimensional fragments of the first.
> A null check alone should turn the crash into a clean error (not tested). `tf32` needs more than that to compile: subgroup-level code stops earlier in the pipeline, in the layout propagation (F493).

# [fuzzer-found][mlir][xegpu] convert-xegpu-to-xevm crashes when converting multi-element vectors of tf32: the type converter passes a null element type to VectorType::get

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`dpas.mlir`:
```mlir
gpu.module @test_kernel [#xevm.target<chip = "pvc">] {
  func.func @dpas(%a: vector<4xtf32>, %b: vector<8xtf32>, %c: vector<8xf32>) -> vector<8xf32> {
    %d = xegpu.dpas %a, %b, %c : vector<4xtf32>, vector<8xtf32>, vector<8xf32> -> vector<8xf32>
    return %d : vector<8xf32>
  }
}
```

Command:
```console
$ mlir-opt dpas.mlir --convert-xegpu-to-xevm
```

This is `@dpas` of `mlir/test/Conversion/XeGPUToXeVM/dpas.mlir`. I changed A from `vector<8xf16>` to `vector<4xtf32>` and B from `vector<16xf16>` to `vector<8xtf32>`. A is 8x8 and B is 8x16 over 16 lanes.

`--convert-vector-to-xegpu` turns a contraction into a two-dimensional `xegpu.dpas` on `tf32`. With `--convert-xegpu-to-xevm` right after it, the crash is the same:

`contract.mlir`:
```mlir
#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
gpu.module @kernels [#xevm.target<chip = "pvc">] {
  func.func @dpas_gemm(%lhs: vector<8x8xtf32>, %rhs: vector<8x16xtf32>, %acc: vector<8x16xf32>) -> vector<8x16xf32> {
    %3 = vector.contract
      {indexing_maps = [#map, #map1, #map2],
      iterator_types = ["parallel", "parallel", "reduction"],
      kind = #vector.kind<add>} %lhs, %rhs, %acc
      : vector<8x8xtf32>, vector<8x16xtf32> into vector<8x16xf32>
    return %3 : vector<8x16xf32>
  }
}
```

Command:
```console
$ mlir-opt contract.mlir --convert-vector-to-xegpu --convert-xegpu-to-xevm
```

## Expected behaviour

The op is lowered, since the target table lists `tf32` as a supported type for A and B. Or the conversion fails with an error, as it does for the unsupported type `i16` in `failed_conversion.mlir`.

## Actual behaviour

Segmentation fault (exit code 139):

```
#4 mlir::TypeStorage::getAbstractType() mlir/include/mlir/IR/TypeSupport.h:181:5
#5 mlir::Type::getDialect() const mlir/include/mlir/IR/Types.h:107:46
#6 mlir::Type::getContext() const mlir/lib/IR/Types.cpp:35:48
#7 mlir::VectorType::get(llvm::ArrayRef<long>, mlir::Type, llvm::ArrayRef<bool>) BuiltinTypes.cpp.inc:0:32
#8 (anonymous namespace)::ConvertXeGPUToXeVMPass::runOnOperation()::'lambda'(mlir::VectorType)::operator()(mlir::VectorType) const mlir/lib/Conversion/XeGPUToXeVM/XeGPUToXeVM.cpp:2374:14
```

The unmodified `f16` test passes. An `xegpu.dpas` with `tf32` only for the accumulator and the result, which the target does not support, crashes in the same way instead of giving an error.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `"convert-xegpu-to-xevm" crash`, `XeGPUToXeVM type converter unsupported element type`, `tf32 LLVM type converter`, `xevm tf32`, `XeGPUToXeVM VectorType::get null element type` on 2026-12-28; no report of this bug found.
- PR #242569 (open) rejects scalable vectors in the same type conversion. It does not check the element type.
- PR #185081 (merged 2026-03-25, for #180107) made `xegpu.dpas` with an unsupported element type fail cleanly. That check is in the pattern and is not reached here, because the operand types are converted first.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observations:**

The conversion for `VectorType` converts the element type and uses the result without a check. Vectors of rank zero or with a single element return before this:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/XeGPUToXeVM/XeGPUToXeVM.cpp#L2366-L2375

The LLVM type converter has no rule for `tf32` and returns a null type. The comment there says that the user has to add a rule for such types:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/LLVMCommon/TypeConverter.cpp#L298-L313

The types that the target supports for A and B:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/XeGPU/uArch/uArchBase.h#L530-L533

`encodePrecision` in the same file maps `tf32` to `xevm::ElemType::TF32`, and `xevm.mma` takes vectors of `tf32`.

**Possible fix direction (not tried):**

Return a null type when the element type has no conversion. The conversion of the operand should then fail with an error. To support `tf32`, also add a conversion for it.

</details>
