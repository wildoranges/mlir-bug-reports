> **Draft note (delete before filing).** F322, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 1: `iree-compile` rejects two unmodified upstream test functions, both valid programs, and a nightly build of 2026-11-03 still compiled them. Against it: a clean error, not a crash or a wrong value; the inputs are unit tests, and no real program was found; and the registered `--tosa-to-linalg-pipeline` stops earlier, because its target is TOSA 1.0 without dynamic shapes.
> That the default changed with PR #235741 comes from reading the code and from two builds of IREE; the commits before and after that PR were not built. IREE was run as the nightly package 3.16.0rc20261223 (`190cf30896f5`, without assertions).
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][tosa] tosa-optional-decompositions writes a dynamic batch size as -1 into tosa.const_shape, which tosa-validate rejects (iree-compile fails on valid programs)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`transpose-conv.mlir`:
```mlir
func.func @transpose_conv2d_strided_dynamic_batch(%arg0: tensor<?x17x15x3xf32>, %arg1: tensor<5x3x5x3xf32>, %arg2: tensor<5xf32>) -> tensor<?x35x47x5xf32> {
  %zp = "tosa.const"() <{values = dense<0.0> : tensor<1xf32>}> : () -> tensor<1xf32>
  %0 = tosa.transpose_conv2d %arg0, %arg1, %arg2, %zp, %zp out_pad([0, 0, 0, 0]) stride([2, 3]) acc_type(f32) : (tensor<?x17x15x3xf32>, tensor<5x3x5x3xf32>, tensor<5xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<?x35x47x5xf32>
  return %0 : tensor<?x35x47x5xf32>
}
```

`depthwise.mlir`:
```mlir
func.func @depthwise_conv2d_as_mul_dynamic_batch_bias(%arg0: tensor<?x10x10x2xf32>, %arg1: tensor<1x1x2x3xf32>, %arg2: tensor<?xf32>) -> tensor<?x10x10x6xf32> {
  %zp = "tosa.const"() <{values = dense<0.0> : tensor<1xf32>}> : () -> tensor<1xf32>
  %0 = tosa.depthwise_conv2d %arg0, %arg1, %arg2, %zp, %zp pad([0, 0, 0, 0]) stride([1, 1]) dilation([1, 1]) acc_type(f32) : (tensor<?x10x10x2xf32>, tensor<1x1x2x3xf32>, tensor<?xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<?x10x10x6xf32>
  return %0 : tensor<?x10x10x6xf32>
}
```

Commands, the same for both files:
```console
$ mlir-opt transpose-conv.mlir --tosa-optional-decompositions \
    --tosa-attach-target="specification_version=1.1.draft extensions=dynamic profiles=pro_fp" --tosa-validate
$ iree-compile transpose-conv.mlir --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=generic -o out.vmfb
```

The functions are `@transpose_conv2d_strided_dynamic_batch` of `mlir/test/Dialect/Tosa/tosa-decompose-transpose-conv.mlir` and `@depthwise_conv2d_as_mul_dynamic_batch_bias` of `tosa-decompose-depthwise.mlir`, unmodified. Those tests run only the decomposition. I ran the first command on the commit above and the second one with IREE `190cf30896f5` (2026-12-22).

## Expected behaviour

Both programs are accepted. Without `--tosa-optional-decompositions` the first command succeeds, and both decompositions allow a dynamic batch size on purpose (PR #168764).

## Actual behaviour

```
transpose-conv.mlir:3:8: error: 'tosa.reshape' op new shape has invalid tensor dimension size -1
```

Both commands report this, for both files. `mlir-opt` reports two more ops in each file. For `transpose-conv.mlir` the last one is

```
transpose-conv.mlir:3:8: error: 'tosa.slice' op size input contains inferable dimension (-1) which does not conform to the TOSA specification
```

The input has no `-1`. The decomposition writes it:

```mlir
    %1 = tosa.const_shape  values(dense<[-1, 35, 47, 5]> : tensor<4xindex>) : () -> !tosa.shape<4>
    %3 = tosa.const_shape  values(dense<[-1, 36, 48, 5]> : tensor<4xindex>) : () -> !tosa.shape<4>
    %4 = tosa.const_shape  values(dense<[-1, 18, 16, 2, 3, 5]> : tensor<6xindex>) : () -> !tosa.shape<6>
```

IREE sets the `dynamic` extension and runs `addTosaToLinalgPasses`, which has the decompositions and later the validation. No option is needed. The IREE nightly 3.14.0rc20261103 compiles both files.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `new shape has invalid tensor dimension size`, `tosa-optional-decompositions dynamic batch`, `tosa-validate reshape -1 dynamic`, `tosa EqualizeRanks dynamic` on 2026-12-23; no report of this bug found.
- `iree-org/iree` was searched for the first message and for `tosa dynamic batch reshape`; nothing found there either.
- PR #182472 added the check for `-1` to `tosa-validate`, behind `strict-op-spec-alignment`. PR #235741 (merged 2026-11-03) made most of these checks the default, also in the pipeline. PR #239046 moved the ones of `tosa.reshape` and gave them the text above.
- PR #168764 allowed the dynamic batch size in the decompositions.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The decompositions put the shape of the result into a constant:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Tosa/Transforms/TosaDecomposeTransposeConv.cpp#L267-L292

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Tosa/Transforms/TosaDecomposeDepthwise.cpp#L80-L91

`getTosaConstShape` turns a dynamic dimension into `-1`:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Tosa/Utils/ConversionUtils.cpp#L191-L194

`tosa-validate` does not accept that any more. Its comment says that dynamic dimensions must be expressed with `tosa.dim`:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Tosa/Transforms/TosaValidation.cpp#L1411-L1418

In `depthwise.mlir`, one of the three shapes with `-1` is not the batch size but the length of the bias. It comes from `EqualizeRanks`:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Tosa/Utils/ConversionUtils.cpp#L157-L164

**Possible fix direction:**

If a dimension is dynamic, build the shape from `tosa.dim` and `tosa.concat_shape`, for the size of the `tosa.slice` as well. `EqualizeRanks` needs the same change; otherwise `depthwise.mlir` is still rejected. I did not try this. The CHECK lines of both decompositions have the `-1` and have to change too.

</details>
