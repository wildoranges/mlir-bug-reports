> **Draft note (delete before filing).** F325, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 1: `iree-compile` fails on two unmodified upstream test functions, both valid programs. F189, F190, F206 and F250 are of the same kind: the declared result type is less static than the computed one. Against it: a clean error; `--tosa-infer-shapes` in front of the pass avoids it; no real program was found; and the registered `--tosa-to-linalg-pipeline` does not contain this pass.
> IREE was run as the nightly package 3.16.0rc20261223 (`190cf30896f5`, without assertions).
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][tosa] tosa-to-tensor creates an invalid tensor.extract_slice when the result type of tosa.slice is more dynamic than its size (iree-compile fails on a valid program)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`slice.mlir`:
```mlir
func.func @slice_nofold_static_to_dynamic(%arg0: tensor<3x4xf32>) -> tensor<?x4xf32> {
  %start = tosa.const_shape values(dense<0> : tensor<2xindex>) : () -> !tosa.shape<2>
  %size = tosa.const_shape values(dense<[3, 4]> : tensor<2xindex>) : () -> !tosa.shape<2>
  %slice = tosa.slice %arg0, %start, %size : (tensor<3x4xf32>, !tosa.shape<2>, !tosa.shape<2>) -> tensor<?x4xf32>
  return %slice : tensor<?x4xf32>
}
```

Commands:
```console
$ mlir-opt slice.mlir --tosa-to-tensor
$ iree-compile slice.mlir --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=generic -o out.vmfb
```

This is `@slice_nofold_static_to_dynamic` of `mlir/test/Dialect/Tosa/canonicalize.mlir`, unmodified. `@slice_nofold` of the same file, where the input is `tensor<?x4xf32>` too, fails in the same way. Both tests only run the canonicalization. I ran the first command on the commit above and the second one with IREE `190cf30896f5` (2026-12-22).

## Expected behaviour

A `tensor.extract_slice` to `tensor<3x4xf32>` and a `tensor.cast` to `tensor<?x4xf32>`. The declared type and the size `[3, 4]` do not contradict each other. The verifier accepts the op, and so does `--tosa-validate` with TOSA 1.1.draft and the `dynamic` extension.

## Actual behaviour

Both commands fail with

```
slice.mlir:4:12: error: expected type to be 'tensor<3x4xf32>' or a rank-reduced version. (size mismatch)
```

With `--verify-each=false` the pass succeeds and leaves this op behind:

```mlir
%0 = "tensor.extract_slice"(%arg0) <{operandSegmentSizes = array<i32: 1, 0, 0, 0>, static_offsets = array<i64: 0, 0>, static_sizes = array<i64: 3, 4>, static_strides = array<i64: 1, 1>}> : (tensor<3x4xf32>) -> tensor<?x4xf32>
```

`--canonicalize` in front of the pass does not help. `--tosa-infer-shapes` does, because it makes the result type static. IREE runs `tosa-to-tensor` before it infers shapes.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `tosa.slice extract_slice "size mismatch"`, `tosa-to-tensor slice dynamic result`, `tosa-validate reshape -1 dynamic` on 2026-12-23; no report of this bug found.
- `iree-org/iree` was searched for `tosa.slice dynamic`; nothing found there either.
- #135389 (closed) was the opposite case, a size of -1 with a static result type. PR #135560 solved it with a canonicalization. `--tosa-to-tensor` alone still fails on such an input (`@slice_dynamic_size_static_output_canonicalize` of `canonicalize.mlir`).
- #254412 and #255130 are the same kind of bug in the lowerings of `tosa.gather` and `tosa.while_loop`.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`SliceConverter` takes the sizes from the constant, but the result type from the op:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/TosaToTensor/TosaToTensor.cpp#L301-L322

The verifier of `tensor.extract_slice` requires the type that follows from the sizes.

**Possible fix direction:**

Create the `tensor.extract_slice` with the inferred type and add a `tensor.cast` if the declared type is different. As a local experiment I did that. The result is then valid for this input, for `@slice_nofold` and for `@slice_dynamic_size_static_output_canonicalize`, and the upstream tests in `Dialect/{Arith,Linalg,LLVMIR,MemRef,OpenACC,SPIRV,Tensor,Tosa,Vector}`, `Conversion` and `Target` give the same results as before.

</details>
