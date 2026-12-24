> **Draft note (delete before filing).** F310, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority conditions 1 and 3: `iree-compile` accepts the function, but the compiled program rejects every valid call (a one-element multiplier with more than one channel), and the upstream lowering gives a silently wrong value that was shown by execution. Against it: no real program was found; the input is an upstream test with one type changed; and a comment in `TosaValidation.cpp` says that dynamic sizes must be known when the backend compiles. Here the size is known, because `per_channel(false)` fixes it to 1.
> The default `--tosa-to-linalg-pipeline` rejects the input, but it also rejects the upstream test it comes from, because its default target has no `dynamic` extension.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][tosa] tosa-to-linalg reads one multiplier per channel for tosa.rescale with per_channel(false) if the size of the multiplier is dynamic (out-of-bounds read, wrong values)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`rescale.mlir`:
```mlir
func.func @rescale(%in: tensor<2xi8>, %multiplier: tensor<?xi32>, %shift: tensor<1xi8>, %in_zp: tensor<1xi8>, %out_zp: tensor<1xi8>) -> tensor<2xi8> {
  %0 = tosa.rescale %in, %multiplier, %shift, %in_zp, %out_zp scale32(true) rounding_mode<DOUBLE_ROUND> per_channel(false) input_unsigned(false) output_unsigned(false) : (tensor<2xi8>, tensor<?xi32>, tensor<1xi8>, tensor<1xi8>, tensor<1xi8>) -> tensor<2xi8>
  return %0 : tensor<2xi8>
}

func.func @main() {
  %in = arith.constant dense<[10, 20]> : tensor<2xi8>
  %shift = arith.constant dense<30> : tensor<1xi8>
  %zp = arith.constant dense<0> : tensor<1xi8>
  // The multiplier has one element, 1 << 30. The 1 << 29 behind it in memory is not part of it.
  %buffer = arith.constant dense<[1073741824, 536870912]> : tensor<2xi32>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %multiplier = tensor.extract_slice %buffer[0] [%c1] [1] : tensor<2xi32> to tensor<?xi32>
  %r = call @rescale(%in, %multiplier, %shift, %zp, %zp) : (tensor<2xi8>, tensor<?xi32>, tensor<1xi8>, tensor<1xi8>, tensor<1xi8>) -> tensor<2xi8>
  %a = tensor.extract %r[%c0] : tensor<2xi8>
  %b = tensor.extract %r[%c1] : tensor<2xi8>
  vector.print %a : i8
  vector.print %b : i8
  return
}
```

Command:
```console
$ mlir-opt rescale.mlir --pass-pipeline='builtin.module(func.func(tosa-to-linalg,tosa-to-arith{include-apply-rescale=true}),one-shot-bufferize{bufferize-function-boundaries},func.func(convert-linalg-to-loops),expand-strided-metadata,lower-affine,convert-scf-to-cf,convert-vector-to-llvm,convert-to-llvm,reconcile-unrealized-casts)' | mlir-runner -e main -entry-point-result=void -shared-libs=$LLVM_BUILD/lib/libmlir_c_runner_utils.so,$LLVM_BUILD/lib/libmlir_runner_utils.so
```

`@rescale` is `@rescale_no_const` of `mlir/test/Conversion/TosaToLinalg/tosa-to-linalg.mlir`. I only changed the type of the multiplier from `tensor<1xi32>` to `tensor<?xi32>`. I ran the command on the commit above.

## Expected behaviour

The multiplier `1 << 30` with a shift of 30 is a multiplication by 1, so the program prints 10 and 20. It does so with `tensor<1xi32>`. With `per_channel(false)` there is only one multiplier. The verifier of `tosa.rescale` says so, and the pseudocode of RESCALE in the TOSA 1.0.1 specification reads element `(per_channel) ? index[rank(input) - 1] : 0`.

## Actual behaviour

The program prints 10 and 10. The second element was scaled with the value behind the multiplier in memory.

`--pass-pipeline='builtin.module(func.func(tosa-to-linalg))'` shows it. The first map after the input is that of the multiplier (`%arg1`), and it follows the last dimension of the input:

```mlir
#map = affine_map<(d0) -> (d0)>
#map1 = affine_map<(d0) -> ()>
%1 = linalg.generic {indexing_maps = [#map, #map, #map1, #map1, #map1, #map], iterator_types = ["parallel"]} ins(%arg0, %arg1, %collapsed, %collapsed_0, %collapsed_1 : tensor<2xi8>, tensor<?xi32>, tensor<i8>, tensor<i8>, tensor<i8>) outs(%0 : tensor<2xi8>)
```

IREE (`d7527a5cff72`) compiles `@rescale` with `--iree-input-type=tosa`. The program then rejects a call with a multiplier of one element: `input1 shape dimension 0 mismatch; expected 2 but have 1`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `tosa.rescale multiplier dynamic`, `tosa.rescale per_channel multiplier`, `setupLinalgGenericOpInputAndIndexingMap` on 2026-12-23; no report of this bug found.
- #238236 (fixed by PR #241992) was another bug in the same function: exactly one of multiplier and shift was a constant.
- PR #251977 (merged) handles `tosa.rescale` with an unranked input or output. It does not change this.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

For a multiplier or shift that is not a constant, `setupLinalgGenericOpInputAndIndexingMap` decides by the static size. Only a size that is written as 1 is read as a scalar. Everything else is read per channel, and `per_channel` is not used:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp#L1832-L1852

The shift goes through the same code. I did not run that case.

**Possible fix direction:**

Decide by `per_channel`. As a local experiment I cast the operand to `tensor<1xi32>` when `per_channel` is false and its size is dynamic. The program then prints 10 and 20, and the tests in `Dialect/{Affine,Arith,Func,GPU,Linalg,MemRef,SCF,SparseTensor,SPIRV,Tensor,Tosa,Vector,XeGPU}`, `Conversion` and `Transforms` give the same results as before. An unranked multiplier takes the same branch and gives an invalid `tosa.apply_scale`. That needs its own check.

</details>
