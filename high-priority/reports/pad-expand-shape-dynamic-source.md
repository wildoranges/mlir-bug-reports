> **Draft note (delete before filing).** F305, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High priority because all three criteria hold: `linalg-fuse-elementwise-ops` is in `--sparsifier` and in the reference backend of torch-mlir, an existing pass produces the input (`--canonicalize`, also at the end of the lowering of torch-mlir), and the result is invalid IR. Condition 1 holds as well: `--sparsifier` rejects a valid program. Against it: the programs are hand-written and no real one was found, the failure is an error and not a silent miscompile, and a comment in the source calls the pass "used only for testing" and to be deprecated.
> Do not say that IREE fails. Its pass `iree-dispatch-creation-bubble-up-expand-shapes` uses the same pattern and gives the same error in `iree-opt`, but `iree-compile` compiled the inputs that were tried, with and without `--iree-flow-enable-pad-handling`.
> The open issue #237353 (F306) is another bug in the next lines of the same pattern. A comment for it is in [237353.md](../../upstream-comments/237353.md); link the two.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][linalg] Moving tensor.expand_shape above tensor.pad keeps the static result shape when the source of the pad is dynamic (invalid IR in linalg-fuse-elementwise-ops and --sparsifier)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`pad.mlir`:
```mlir
func.func @pad_expand(%a: tensor<?x2xi32>) -> tensor<3x4x5xi32> {
  %c0 = arith.constant 0 : i32
  %p = tensor.pad %a low[0, 1] high[0, 2] {
  ^bb0(%i: index, %j: index):
    tensor.yield %c0 : i32
  } : tensor<?x2xi32> to tensor<12x5xi32>
  %e = tensor.expand_shape %p [[0, 1], [2]] output_shape [3, 4, 5] : tensor<12x5xi32> into tensor<3x4x5xi32>
  return %e : tensor<3x4x5xi32>
}

func.func @main() {
  %full = arith.constant dense<7> : tensor<12x2xi32>
  %a = tensor.cast %full : tensor<12x2xi32> to tensor<?x2xi32>
  %r = call @pad_expand(%a) : (tensor<?x2xi32>) -> tensor<3x4x5xi32>
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %c0 = arith.constant 0 : index
  %c0_i32 = arith.constant 0 : i32
  %row = vector.transfer_read %r[%c2, %c3, %c0], %c0_i32 {in_bounds = [true]} : tensor<3x4x5xi32>, vector<5xi32>
  vector.print %row : vector<5xi32>
  return
}
```

Commands:
```console
$ mlir-opt pad.mlir --linalg-fuse-elementwise-ops
$ mlir-opt pad.mlir --sparsifier
```

A `tensor.pad` with a dynamic source and a static result is what `--canonicalize` creates when it folds a `tensor.cast` into the pad. In `pad-cast.mlir` both are dynamic:
```mlir
func.func @pad_cast_expand(%a: tensor<?x2xi32>) -> tensor<3x4x5xi32> {
  %c0 = arith.constant 0 : i32
  %p = tensor.pad %a low[0, 1] high[0, 2] {
  ^bb0(%i: index, %j: index):
    tensor.yield %c0 : i32
  } : tensor<?x2xi32> to tensor<?x5xi32>
  %c = tensor.cast %p : tensor<?x5xi32> to tensor<12x5xi32>
  %e = tensor.expand_shape %c [[0, 1], [2]] output_shape [3, 4, 5] : tensor<12x5xi32> into tensor<3x4x5xi32>
  return %e : tensor<3x4x5xi32>
}
```

```console
$ mlir-opt pad-cast.mlir --canonicalize --linalg-fuse-elementwise-ops
```

The functions follow `@expand_shape_with_producer_pad` of `mlir/test/Dialect/Linalg/reshape_fusion.mlir`. I ran the commands on the commit above.

## Expected behaviour

The program compiles and prints the row `( 0, 7, 7, 0, 0 )`. It does so when I lower it without this pass.

## Actual behaviour

The first two commands give

```
pad.mlir:7:8: error: 'tensor.expand_shape' op expected dimension 0 of collapsed type to be static value of 12
```

and the third one gives the same error for its `tensor.expand_shape`. With `--verify-each=false` the first command succeeds and leaves this op behind:

```mlir
%9 = "tensor.expand_shape"(%arg0) <{reassociation = [[0, 1], [2]], static_output_shape = array<i64: 3, 4, 2>}> : (tensor<?x2xi32>) -> tensor<3x4x2xi32>
```

torch-mlir (`9a0121c40073`) reaches it too. I wrote torch IR with a constant pad, a `torch.tensor_static_info_cast` to a static size, and an `aten.unflatten.int`. `torch-backend-to-linalg-on-tensors-backend-pipeline` lowers it to a pad with a dynamic source and a static result. The next two passes of the reference backend are `linalg-generalize-named-ops` and `linalg-fuse-elementwise-ops`, and the second one fails with this error.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `FoldReshapeWithProducerPadOpByExpansion`, `linalg-fuse-elementwise-ops tensor.pad`, `expand_shape tensor.pad dynamic source static result`, `"of collapsed type to be static value"` on 2026-12-23; no report of this bug found.
- #237353 (open) is another bug in the same pattern: the size operands of the new `tensor.expand_shape` may be defined after it. Here all sizes are static.
- The pattern was added in PR #168888. PR #136681 (open since April 2025) proposes a similar one.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`FoldReshapeWithProducerPadOpByExpansion` starts from the shape of the old `tensor.expand_shape`. It replaces the sizes only for the groups with one dimension:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Linalg/Transforms/ElementwiseOpFusion.cpp#L1460-L1477

A group with several dimensions is never padded, so its sizes are the same in the source and in the result of the pad. But the source type can say less about them. Here it has `?` where the result has 12, and `tensor.expand_shape` does not accept `?` expanded to `3x4`. `tensor.pad` allows a result type that is more static than the inferred one.

**Possible fix direction:**

Either do not match when a group with several dimensions is dynamic on one side only, or cast the source to the static size first. As a local experiment I did the first, together with the insertion point that PR #242883 proposed for #237353. The three commands then succeed, and the tests in `Dialect/{Affine,Arith,Func,GPU,Linalg,MemRef,SCF,SparseTensor,SPIRV,Tensor,Tosa,Vector,XeGPU}`, `Conversion` and `Transforms` give the same results as before. The cast would keep the rewrite.

</details>
