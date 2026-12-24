> **Draft note (delete before filing).** F275, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 3: a production pass gives a silently wrong result that was shown by execution, and an upstream pass produces the input. Against it: the layout of the XeGPU example is not the default one, and no program of the corpora we counted (IREE, torch-mlir, onnx-mlir, upstream tests) reaches the pattern.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][vector] FromElementsToShapeCast ignores dynamic extract indices (--canonicalize replaces a lookup with row 0, silently wrong)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`row.mlir` reads one row of a table:
```mlir
func.func @row(%i: index) -> vector<2xi8> {
  %table = arith.constant dense<[[1, 2], [3, 4]]> : vector<2x2xi8>
  %0 = vector.extract %table[%i, 0] : i8 from vector<2x2xi8>
  %1 = vector.extract %table[%i, 1] : i8 from vector<2x2xi8>
  %2 = vector.from_elements %0, %1 : vector<2xi8>
  return %2 : vector<2xi8>
}
```

`store.mlir` stores a constant with a different row in every lane:
```mlir
gpu.module @xevm_module {
  gpu.func @store_table(%m: !xegpu.mem_desc<16x2xf16>) {
    %0 = arith.constant
      {layout_result_0 = #xegpu.layout<lane_layout = [16, 1], lane_data = [1, 2], order = [0, 1]>}
      dense<[[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0], [8.0, 9.0], [10.0, 11.0], [12.0, 13.0], [14.0, 15.0], [16.0, 17.0], [18.0, 19.0], [20.0, 21.0], [22.0, 23.0], [24.0, 25.0], [26.0, 27.0], [28.0, 29.0], [30.0, 31.0]]> : vector<16x2xf16>
    xegpu.store_matrix %0, %m[0, 0] <{layout = #xegpu.layout<lane_layout = [16, 1], lane_data = [1, 2], order = [0, 1]>}> : vector<16x2xf16>, !xegpu.mem_desc<16x2xf16>
    gpu.return
  }
}
```

Commands:
```console
$ mlir-opt row.mlir --canonicalize
$ mlir-opt store.mlir --xegpu-sg-to-lane-distribute --canonicalize
```

In `store.mlir`, `--xegpu-sg-to-lane-distribute` creates the `vector.from_elements`. `--gpu-lower-to-xevm-pipeline` runs these two passes one after the other as well. The input is based on `@arith_constant_non_splat_2d_vertical_lanedata` of `mlir/test/Dialect/XeGPU/sg-to-lane-distribute-unit.mlir`, with another layout (`lane_data = [1, 2]`) and a `xegpu.store_matrix` as the user of the constant.

I ran the commands shown here and below on the commit above.

## Expected behaviour

`@row` returns row `%i` of the table. In `store.mlir`, lane *i* stores row *i* of the constant.

## Actual behaviour

`@row` always returns row 0:

```mlir
  func.func @row(%arg0: index) -> vector<2xi8> {
    %cst = arith.constant dense<[1, 2]> : vector<2xi8>
    return %cst : vector<2xi8>
  }
```

In `store.mlir`, every lane stores row 0:

```mlir
      %cst = arith.constant dense<[[0.000000e+00, 1.000000e+00]]> : vector<1x2xf16>
      %0 = gpu.lane_id
      %1 = arith.remui %0, %c16 : index
      %2 = arith.remui %1, %c16 : index
      xegpu.store_matrix %cst, %arg0[%2, %c0] : vector<1x2xf16>, !xegpu.mem_desc<16x2xf16>, index, index
```

Before `--canonicalize`, the output of the distribution pass is right: it extracts both elements with an index computed from `gpu.lane_id`. With `--canonicalize=disable-patterns=FromElementsToShapeCast` it stays right. I read this from the IR and did not run it on a device. This input does not get through the whole `--gpu-lower-to-xevm-pipeline`: that stops later, because `convert-gpu-to-llvm-spv` does not accept a `mem_desc` argument.

A program that prints every row of a table shows the wrong values on the CPU. `print.mlir`:
```mlir
func.func @main() {
  %0 = arith.constant dense<[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]> : vector<4x2xf32>
  affine.for %i0 = 0 to 4 {
    %1 = vector.extract %0[%i0, 0] : f32 from vector<4x2xf32>
    %2 = vector.extract %0[%i0, 1] : f32 from vector<4x2xf32>
    %3 = vector.from_elements %1, %2 : vector<2xf32>
    vector.print %3 : vector<2xf32>
  }
  return
}
```

```console
$ LOWER='func.func(affine-loop-unroll{unroll-factor=4}),convert-vector-to-scf,lower-affine,convert-scf-to-cf,convert-vector-to-llvm,convert-arith-to-llvm,convert-func-to-llvm,convert-cf-to-llvm,reconcile-unrealized-casts'
$ RUN="mlir-runner -e main -entry-point-result=void -shared-libs=$BUILD/lib/libmlir_c_runner_utils.so"
$ mlir-opt print.mlir --pass-pipeline="builtin.module($LOWER)" | $RUN
( 1, 2 )
( 3, 4 )
( 5, 6 )
( 7, 8 )
$ mlir-opt print.mlir --pass-pipeline="builtin.module(canonicalize,$LOWER)" | $RUN
( 1, 2 )
( 1, 2 )
( 1, 2 )
( 1, 2 )
```

If the table is a function argument instead of a constant, the result is invalid IR:

```mlir
func.func @f(%table: vector<2x2xi8>, %i: index) -> vector<2xi8> {
  %0 = vector.extract %table[%i, 0] : i8 from vector<2x2xi8>
  %1 = vector.extract %table[%i, 1] : i8 from vector<2x2xi8>
  %2 = vector.from_elements %0, %1 : vector<2xi8>
  return %2 : vector<2xi8>
}
```

```console
$ mlir-opt argument.mlir --canonicalize
argument.mlir:4:8: error: 'vector.extract' op mismatch between dynamic and static positions (kDynamic marker but no corresponding dynamic position) -- this can only happen due to an incorrect fold/rewrite
```

Different indices are not noticed either: `vector.from_elements` of `%table[%i, 0]` and `%table[%j, 1]` is also replaced by `dense<[1, 2]>`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `FromElementsToShapeCast`, `from_elements dynamic extract`, `from_elements miscompile`, `vector.extract dynamic index wrong value canonicalize`, `kDynamic marker but no corresponding dynamic position` on 2026-12-22; no report of this bug found.
- The pattern was added by PR #139819. PR #205575 added the distribution of constants that creates such ops.
- Same class: PR #68333 fixed another fold of `vector.extract` that dropped the dynamic indices, and added the verifier check above.
- PR #251867 (open) also changes `ExtractOp::fold`, for constant indices that become the poison index. From reading it, it does not cover this.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The pattern only looks at `extractOp.getStaticPosition()`. A dynamic index is the marker `kDynamic` there, so any two dynamic indices compare equal. The new `vector.extract` is then created from the static position only, without the dynamic operands:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/IR/VectorOps.cpp#L3067-L3110

If the source is a constant or a `vector.from_elements`, this op is folded at once, and the verifier never sees it.

**Possible fix direction:**

Do not match when an extract has a dynamic position. As a local experiment I added a check of `extractOp.hasDynamicPosition()`. All inputs above are then right, and the tests in `Dialect/Vector`, `Dialect/XeGPU`, `Dialect/Linalg` and `Conversion` still pass.

</details>
