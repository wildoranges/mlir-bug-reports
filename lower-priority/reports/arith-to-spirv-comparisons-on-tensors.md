> Draft, not filed. I do not plan to file it unless someone asks. F428.
> Lower because no pipeline was found that has tensors at this conversion, and because the best outcome is that the ops are not converted: `convert-arith-to-spirv` would still fail, with a clean error.
> [PR #242751](https://github.com/llvm/llvm-project/pull/242751) (open) adds the missing check to four other patterns of the same file, which cover five ops. A comment there that names the comparisons may do instead of an issue.

# [fuzzer-found][mlir][spirv] convert-arith-to-spirv turns arith.cmpi and arith.cmpf on tensors into SPIR-V comparisons of arrays (invalid IR)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`cmp.mlir`:
```mlir
func.func @test_cmpi_tensor(%arg0 : tensor<8x8xi32>, %arg1 : tensor<8x8xi32>) -> tensor<8x8xi1> {
  %0 = arith.cmpi slt, %arg0, %arg1 : tensor<8x8xi32>
  return %0 : tensor<8x8xi1>
}

// -----

func.func @cmpf(%arg0: tensor<f32>, %arg1: tensor<f32>) -> tensor<i1> {
  %0 = arith.cmpf olt, %arg0, %arg1 : tensor<f32>
  return %0 : tensor<i1>
}

// -----

func.func @arith_cmpf_tensor(%arg0: tensor<5xf32>, %arg1: tensor<5xf32>) -> tensor<5xi1> {
  %t = arith.cmpf uno, %arg0, %arg1 : tensor<5xf32>
  return %t: tensor<5xi1>
}
```

Command:
```console
$ mlir-opt cmp.mlir --split-input-file --convert-arith-to-spirv
```

These are functions of upstream tests: `@test_cmpi_tensor` of `mlir/test/Dialect/Arith/ops.mlir` with `i32` for `i64`, and, unmodified, `@cmpf` of `mlir/test/Dialect/Linalg/convert-elementwise-to-linalg.mlir` and `@arith_cmpf_tensor` of `mlir/test/Conversion/ArithToEmitC/arith-to-emitc-unsupported.mlir`.

## Expected behaviour

The patterns do not match, as for other `arith` ops on tensors. For `arith.trunci`, `arith.uitofp` and `arith.sitofp`, the tests of this conversion expect `failed to legalize operation` (`arith-to-spirv-unsupported.mlir`, `arith-itofp-tensor-regression.mlir`). `convert-scf-to-spirv` and `convert-tensor-to-spirv`, which have the same patterns, would leave the op in place: with `arith.sitofp` on a tensor, or with the first function on `i64`, both succeed.

## Actual behaviour

```
cmp.mlir:2:8: error: 'spirv.SLessThan' op operand #0 must be 8/16/32/64-bit integer or fixed-length vector of 8/16/32/64-bit integer values of length 2/3/4/8/16 of ranks 1, but got '!spirv.array<64 x i32>'
cmp.mlir:9:8: error: 'spirv.FOrdLessThan' op operand #0 must be 16/32/64-bit float or fixed-length vector of 16/32/64-bit float values of length 2/3/4/8/16 of ranks 1, but got '!spirv.array<1 x f32>'
cmp.mlir:16:8: error: 'spirv.IsNan' op operand #0 must be 16/32/64-bit float or fixed-length vector of 16/32/64-bit float values of length 2/3/4/8/16 of ranks 1, but got '!spirv.array<5 x f32>'
```

With `--convert-scf-to-spirv` or `--convert-tensor-to-spirv`, the errors are the same. With a `Kernel` target, the third function gives `spirv.Unordered` on arrays.

The comparisons are not the only ops. I tried 39 other functions with one `arith` op on `tensor<4xf32>`, `tensor<4xi32>` and similar types: 24 of them gave an op that the verifier rejects, for example `arith.addf`, `arith.addi`, `arith.maxsi`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ArithToSPIRV tensor`, `convert-arith-to-spirv tensor`, `arith.cmpf spirv tensor`, `arith.cmpi spirv tensor`, `CmpFOpPattern`, `CmpIOpPattern`, `CmpFOpNanNonePattern`, `"spirv.IsNan"`, `"spirv.FOrdLessThan"`, `"spirv.SLessThan" tensor`, `"but got '!spirv.array"`, `arith.addf tensor "spirv.FAdd"` on 2026-12-28; no report about the comparisons found.
- The same kind of bug in other patterns of the file: #231878, #239598 and #240285 (open) are crashes of `arith.addui_extended` and `arith.floordivsi` on tensors. PR #242751 (open) makes the patterns for `ceildivui`, `ceildivsi`, `floordivsi`, `addui_extended` and `subui_extended` skip arrays and adds arrays to `ConstantOp::getZero` and `getOne`; it does not change the patterns for comparisons, and these reproducers do not call the two helpers.
- #178214 (`arith.trunci`) and #226380 (`arith.uitofp`, PR #227102) were fixed.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The type converter turns the tensors of these examples into a `!spirv.array`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/Transforms/SPIRVConversion.cpp#L540

`CmpIOpPattern` excludes boolean scalars and vectors, checks that the type can be converted, and checks the bitwidth for unsigned predicates. It does not check for an array. `CmpFOpPattern`, `CmpFOpNanKernelPattern` and `CmpFOpNanNonePattern` do not look at the type. All of them pass the converted operands to ops that take scalars and vectors:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/ArithToSPIRV/ArithToSPIRV.cpp#L1266-L1284

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/ArithToSPIRV/ArithToSPIRV.cpp#L1313-L1320

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/ArithToSPIRV/ArithToSPIRV.cpp#L1353-L1386

The rewritten comparison has a single `i1` as its result, whatever the number of elements, so accepting arrays in these ops would not be enough.

`MathToSPIRV` checks the source types in one helper that its patterns share, with the comment that only scalars and vectors are expected at this point:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/MathToSPIRV/MathToSPIRV.cpp#L51-L54

**Possible fix direction (not tried):**

Return a match failure unless the converted operands are scalars or vectors, with a helper that the other elementwise patterns of the file can use as well.

</details>
