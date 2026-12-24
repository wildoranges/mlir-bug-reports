> Draft, not filed. I do not plan to file it unless someone asks. F323.
> Lower because there is no numeric example: what is lost is a requirement on the precision of the result. No pipeline was found that decomposes the op and then uses the attribute. `--tosa-to-linalg-pipeline` ignores `local_bound` anyway, and the conversion to SPIR-V, which uses it, is not known to run after this pass.
> The author of PR #146883 wrote in its discussion that they would pass the attribute on in this decomposition. The PR was abandoned for another reason.

# [fuzzer-found][mlir][tosa] tosa-optional-decompositions drops local_bound(true) of tosa.transpose_conv2d

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`mxfp.mlir`:
```mlir
func.func @test_transpose_conv2d_mxfp(%arg0: tensor<1x4x4x32x!tosa.block_scaled<BLOCK_SHAPE_32:f8E8M0FNU:f4E2M1FN>>, %arg1: tensor<8x1x1x32x!tosa.block_scaled<BLOCK_SHAPE_32:f8E8M0FNU:f4E2M1FN>>, %arg2: tensor<8xf16>) -> tensor<1x4x4x8xf16> {
  %input_zp = "tosa.const"() <{values = dense<0.0> : tensor<1xf32>}> : () -> tensor<1xf32>
  %weight_zp = "tosa.const"() <{values = dense<0.0> : tensor<1xf32>}> : () -> tensor<1xf32>
  %0 = tosa.transpose_conv2d %arg0, %arg1, %arg2, %input_zp, %weight_zp out_pad([0, 0, 0, 0]) stride([1, 1]) acc_type(f16) local_bound(true) : (tensor<1x4x4x32x!tosa.block_scaled<BLOCK_SHAPE_32:f8E8M0FNU:f4E2M1FN>>, tensor<8x1x1x32x!tosa.block_scaled<BLOCK_SHAPE_32:f8E8M0FNU:f4E2M1FN>>, tensor<8xf16>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x4x4x8xf16>
  return %0 : tensor<1x4x4x8xf16>
}
```

Command:
```console
$ mlir-opt mxfp.mlir --tosa-optional-decompositions
```

This is `@test_transpose_conv2d_mxfp` of `mlir/test/Dialect/Tosa/tosa-validation-version-1p1-valid.mlir`, unmodified. I ran the command on the commit above.

## Expected behaviour

The `tosa.conv2d` that replaces the op has `local_bound(true)` too. In the TOSA specification the attribute asks for the precision of a direct dot product. The default `false` allows fast convolution algorithms that are less precise.

## Actual behaviour

```mlir
%1 = tosa.conv2d %arg0, %arg1, %arg2, %0, %0 pad([0, 0, 0, 0]) stride([1, 1]) dilation([1, 1]) acc_type(f16) local_bound(false) : ...
```

The pass succeeds without a message. With a stride other than 1 the op is decomposed by another pattern, which drops the attribute as well: `@transpose_conv2d_strided` of `tosa-decompose-transpose-conv.mlir`, with `local_bound(true)` added, gives a `tosa.conv2d` with `local_bound(false)`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `tosa local_bound`, `transpose_conv2d decompose local_bound` on 2026-12-23; no report of this bug found.
- PR #146883 (closed 2025-07-07, not merged) wanted to pass `local_bound` on to linalg. This decomposition came up in its discussion.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

Both patterns pass `acc_type` to the new `tosa.conv2d`, but not `local_bound`:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Tosa/Transforms/TosaDecomposeTransposeConv.cpp#L77-L82

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Tosa/Transforms/TosaDecomposeTransposeConv.cpp#L250-L258

The canonicalization that rebuilds a convolution (`ConvPadFoldAdaptor` in `TosaCanonicalizations.cpp`) keeps it.

**Possible fix direction:**

Pass `op.getLocalBound()` in both places. As a local experiment I did that. The attribute is then kept, and the upstream tests in `Dialect/{Arith,Linalg,LLVMIR,MemRef,OpenACC,SPIRV,Tensor,Tosa,Vector}`, `Conversion` and `Target` give the same results as before.

</details>
