# [fuzzer-found][mlir][linalg][tensor] FoldConcatsOfFill replaces tensor.concat by a fill of a different type (invalid IR in --canonicalize; iree-compile fails on a valid program)

## LLVM version and environment

- Commit: `4c1d8c919dca9542fa703245445f8c8523a44d61` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux
- IREE runs: `d7527a5cff72` (assertions on), whose bundled llvm-project (`d894eac409`) has the same code as the commit above

## Reproducer

`repro.mlir`:
```mlir
func.func @f(%a: index, %b: index, %n: index) -> tensor<5x8x?xf32> {
  %cst = arith.constant 0.0 : f32
  %e0 = tensor.empty(%a, %n) : tensor<5x?x?xf32>
  %f0 = linalg.fill ins(%cst : f32) outs(%e0 : tensor<5x?x?xf32>) -> tensor<5x?x?xf32>
  %e1 = tensor.empty(%b, %n) : tensor<5x?x?xf32>
  %f1 = linalg.fill ins(%cst : f32) outs(%e1 : tensor<5x?x?xf32>) -> tensor<5x?x?xf32>
  %0 = tensor.concat dim(1) %f0, %f1 : (tensor<5x?x?xf32>, tensor<5x?x?xf32>) -> tensor<5x8x?xf32>
  return %0 : tensor<5x8x?xf32>
}
```

`program.mlir`, a complete program for IREE:
```mlir
func.func @main(%t: tensor<5x?xf32>, %u: tensor<5x?xf32>) -> tensor<5x8xf32> {
  %cst = arith.constant 0.0 : f32
  %c1 = arith.constant 1 : index
  %a = tensor.dim %t, %c1 : tensor<5x?xf32>
  %b = tensor.dim %u, %c1 : tensor<5x?xf32>
  %e0 = tensor.empty(%a) : tensor<5x?xf32>
  %f0 = linalg.fill ins(%cst : f32) outs(%e0 : tensor<5x?xf32>) -> tensor<5x?xf32>
  %e1 = tensor.empty(%b) : tensor<5x?xf32>
  %f1 = linalg.fill ins(%cst : f32) outs(%e1 : tensor<5x?xf32>) -> tensor<5x?xf32>
  %0 = tensor.concat dim(1) %f0, %f1 : (tensor<5x?xf32>, tensor<5x?xf32>) -> tensor<5x8xf32>
  return %0 : tensor<5x8xf32>
}
```

Commands:
```console
$ mlir-opt repro.mlir --canonicalize
$ iree-compile --output-format=vm-bytecode --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=generic program.mlir -o program.vmfb
```

Both inputs are valid: `tensor.concat` accepts any result type that is compatible with the inferred one, and `InferConcatResultType` in the tensor dialect exists to handle declared types that differ from it.

**How such input arises.** torch-mlir lowers `torch.aten.cat` to `tensor.concat` with the result type of the Torch op, which can be more static than the operands. `iree-compile --iree-input-type=torch` fails on this Torch program too (`'hal.tensor.barrier' op failed to verify that all of {sources, results} have same type`):

```mlir
func.func @main(%n: !torch.int, %m: !torch.int) -> !torch.vtensor<[5,8],f32> attributes {torch.assume_strict_symbolic_shapes} {
  %int5 = torch.constant.int 5
  %int1 = torch.constant.int 1
  %none = torch.constant.none
  %s0 = torch.prim.ListConstruct %int5, %n : (!torch.int, !torch.int) -> !torch.list<int>
  %z0 = torch.aten.zeros %s0, %none, %none, %none, %none : !torch.list<int>, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[5,?],f32>
  %s1 = torch.prim.ListConstruct %int5, %m : (!torch.int, !torch.int) -> !torch.list<int>
  %z1 = torch.aten.zeros %s1, %none, %none, %none, %none : !torch.list<int>, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[5,?],f32>
  %l = torch.prim.ListConstruct %z0, %z1 : (!torch.vtensor<[5,?],f32>, !torch.vtensor<[5,?],f32>) -> !torch.list<vtensor>
  %r = torch.aten.cat %l, %int1 : !torch.list<vtensor>, !torch.int -> !torch.vtensor<[5,8],f32>
  return %r : !torch.vtensor<[5,8],f32>
}
```

I ran the commands shown here and below on the commit above.

## Expected behaviour

`--canonicalize` should produce valid IR, for example by casting the new fill to the type of the original `tensor.concat`.

## Actual behaviour

```console
$ mlir-opt repro.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt repro.mlir --canonicalize
repro.mlir:8:3: error: type of return operand 0 ('tensor<5x?x?xf32>') doesn't match function result type ('tensor<5x8x?xf32>') in function @f
```

With two different fill values the fold does not apply and `--canonicalize` succeeds.

`iree-compile` fails in its `CanonicalizerPass` (it compiles when the two fill values differ):

```console
$ iree-compile --output-format=vm-bytecode --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=generic program.mlir -o program.vmfb
program.mlir:11:3: error: 'util.return' op type of return operand 0 ('tensor<5x?xf32>') doesn't match function result type ('tensor<5x8xf32>')
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `FoldConcatsOfFill`, `tensor.concat linalg.fill canonicalize`, `tensor.concat fill fold type mismatch`, `concat of fills canonicalization` on 2026-12-22; no report of this bug found.
- The pattern was added by PR #98995. The open PR #195619 adds another fill canonicalization next to it and does not change it.

## AI Declaration

This testcase was generated by an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The fold builds the new `tensor.concat` without a result type, so it gets the inferred one, and then replaces the original op with a `linalg.fill` of that type:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/Linalg/IR/LinalgOps.cpp#L1102-L1105

A declared type that is *less* static than the inferred one can fail in the same way, but only if this pattern runs before `InferConcatResultType`:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/Tensor/IR/TensorOps.cpp#L875-L898

**Possible fix direction (hypothesis):**

Insert a `tensor.cast` to the original result type when the types differ, or pass the original type to the new `tensor.concat`.

</details>
