> **Draft note (delete before filing).** F260, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High, but the weakest of the list: `iree-compile` fails on a valid program, and `--lower-quant-ops` produces the same `shape.shape_of`. Both programs are hand-written, and the frontends I looked at (torch-mlir, onnx-mlir, IREE's StableHLO input) give `shape.shape_of` of a ranked tensor a static result type, which does not trigger the bug.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][shape] ShapeOfFromReshape builds an arith.index_cast between different tensor shapes (invalid IR in --canonicalize; iree-compile fails on a valid program)

## LLVM version and environment

- Commit: `4c1d8c919dca9542fa703245445f8c8523a44d61` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux
- IREE runs: `d7527a5cff72` (assertions on), whose bundled llvm-project (`d894eac409`) has the same code as the commit above

## Reproducer

`repro.mlir` returns the shape of a tensor that was reshaped with a `tensor<3xi32>` shape operand. It is the upstream test `@shape_of_from_reshape_int_to_index` (`mlir/test/Dialect/Shape/canonicalize.mlir`) with a dynamic result type of `shape.shape_of`, more dynamic sizes in the reshaped type, and a cast of the result to `i64`:
```mlir
func.func @f(%arg0: tensor<?x1xf32>, %arg1: tensor<3xi32>) -> tensor<?xi64> {
  %0 = tensor.reshape %arg0(%arg1) : (tensor<?x1xf32>, tensor<3xi32>) -> tensor<?x?x?xf32>
  %1 = shape.shape_of %0 : tensor<?x?x?xf32> -> tensor<?xindex>
  %2 = arith.index_cast %1 : tensor<?xindex> to tensor<?xi64>
  return %2 : tensor<?xi64>
}
```

`quant.mlir` does not contain a `shape.shape_of`; `--lower-quant-ops` creates it:
```mlir
!qalias = !quant.uniform<i8:f32, 2.0:10>
func.func @quantize(%data: tensor<?xf32>, %shape: tensor<3xi32>) -> tensor<*x!qalias> {
  %0 = tensor.reshape %data(%shape) : (tensor<?xf32>, tensor<3xi32>) -> tensor<*xf32>
  %1 = quant.qcast %0 : tensor<*xf32> to tensor<*x!qalias>
  return %1 : tensor<*x!qalias>
}
```

Commands:
```console
$ mlir-opt repro.mlir --canonicalize
$ iree-compile --output-format=vm-bytecode --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=generic repro.mlir -o repro.vmfb
$ mlir-opt quant.mlir --lower-quant-ops --canonicalize
```

Both inputs verify. `quant.mlir` combines a shape operand of static size with an unranked result, which the description of `tensor.reshape` does not list, but the upstream tests of this pattern do the same. These tests have a `tensor<3xi32>` shape operand (`@shape_of_from_reshape_int_to_index`) and a dynamic result type for a static shape (`@shape_of_from_reshape_static_to_dynamic`, both in `mlir/test/Dialect/Shape/canonicalize.mlir`), but not the two together.

I ran the commands shown here and below on the commit above.

## Expected behaviour

`--canonicalize` should produce valid IR: the shape operand cast to `index`, then to `tensor<?xindex>`.

## Actual behaviour

```console
$ mlir-opt repro.mlir --canonicalize
repro.mlir:3:8: error: 'arith.index_cast' op failed to verify that input and output have the same tensor dimensions
  %1 = shape.shape_of %0 : tensor<?x?x?xf32> -> tensor<?xindex>
       ^
repro.mlir:3:8: note: see current operation: %0 = "arith.index_cast"(%arg1) : (tensor<3xi32>) -> tensor<?xindex>
```

`iree-compile` stops at the same place. When the result type of `shape.shape_of` is written as `tensor<3xindex>`, and the types after it follow, the program compiles and returns the right shape (`1 2 3` for a 6x1 input reshaped to 1x2x3):

```console
$ iree-compile --output-format=vm-bytecode --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=generic repro.mlir -o repro.vmfb
repro.mlir:3:8: error: 'arith.index_cast' op failed to verify that input and output have the same tensor dimensions
  %1 = shape.shape_of %0 : tensor<?x?x?xf32> -> tensor<?xindex>
       ^
repro.mlir:3:8: note: see current operation: %0 = "arith.index_cast"(%arg1) : (tensor<3xi32>) -> tensor<?xindex>
```

`--lower-quant-ops` takes the shape of the unranked tensor with `shape.shape_of %reshape : tensor<*xf32> -> tensor<?xindex>`, and its output is valid. `--canonicalize` then fails in the same way:

```console
$ mlir-opt quant.mlir --lower-quant-ops -o /dev/null && echo ok
ok
$ mlir-opt quant.mlir --lower-quant-ops --canonicalize
quant.mlir:4:8: error: 'arith.index_cast' op failed to verify that input and output have the same tensor dimensions
  %1 = quant.qcast %0 : tensor<*xf32> to tensor<*x!qalias>
       ^
quant.mlir:4:8: note: see current operation: %3 = "arith.index_cast"(%arg1) : (tensor<3xi32>) -> tensor<?xindex>
```

With `tensor<3xindex>` instead of `tensor<3xi32>` in `quant.mlir`, both passes succeed.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ShapeOfFromReshape`, `shape_of tensor.reshape`, `shape_of index_cast`, `LowerQuantOps unranked` on 2026-12-22; no report of this bug found.
- The pattern was added by PR #98531 (2024-07). PR #134234 (2025-04) added the `arith.index_cast` for a program from Keras 3 and covers equal shapes only.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

For different element types the pattern casts directly to the result type of `shape.shape_of`. `arith.index_cast` needs the same dimensions on both sides. The comment above it assumes that the shapes are then identical, but nothing ensures this:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/Shape/IR/Shape.cpp#L1758-L1780

`--lower-quant-ops` always asks for `tensor<?xindex>`:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/Quant/Transforms/LowerQuantOps.cpp#L93-L96

**Possible fix direction (hypothesis):**

Cast to `index` without changing the shape, then add a `tensor.cast` if the type still differs.

</details>
