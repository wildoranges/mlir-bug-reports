> **Draft note (delete before filing).** For iree-org/iree, not llvm-project. F288. Not filed.
> Low priority: IREE hardly supports unranked tensors, and the report says so. A similar crash on a function signature was accepted and turned into an error (#24846).
> The text was drafted with AI; read it and re-run the commands before filing. The headings are those of IREE's bug report form (component: Compiler).

# Canonicalization asserts on tensor.rank and tensor.dim of an unranked tensor

## What happened?

`iree-compile` asserts when a program casts a ranked tensor to an unranked one and asks for its shape. The signature of the function is ranked.

I know that IREE hardly supports unranked tensors. I would expect an error message, as #24872 added for unranked types in function signatures. The program is hand-written; I have not seen a real model that does this.

## Steps to reproduce your issue

`repro.mlir`:

```mlir
func.func @f(%a: tensor<?x4xf32>) -> tensor<?xi64> {
  %u = tensor.cast %a : tensor<?x4xf32> to tensor<*xf32>
  %s = shape.shape_of %u : tensor<*xf32> -> tensor<?xindex>
  %r = arith.index_cast %s : tensor<?xindex> to tensor<?xi64>
  return %r : tensor<?xi64>
}
```

```console
$ iree-compile --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=generic --iree-input-type=stablehlo repro.mlir -o out.vmfb
Assertion `(*this).hasRank() && "cannot query rank of unranked shaped type"' failed.
```

`tensor.dim` with a constant index has the same problem. `dim.mlir`:

```mlir
func.func @dim(%arg0: tensor<*xf32>) -> index {
  %c0 = arith.constant 0 : index
  %0 = tensor.dim %arg0, %c0 : tensor<*xf32>
  return %0 : index
}
```

```console
$ iree-opt dim.mlir --pass-pipeline='builtin.module(func.func(iree-flow-canonicalize,iree-flow-initialize-empty-tensors))'
Assertion `(*this).hasRank() && "cannot query rank of unranked shaped type"' failed.
```

The second pass is only there to load the Flow dialect. `mlir-opt --canonicalize` accepts both inputs.

## Version information

IREE `d7527a5cff72` (2026-12-11), `RelWithDebInfo` with assertions, x86_64 Linux. The two patterns are the same on `main` @ `77e000f142d9` (2026-12-22); I did not build `main`.

## Additional context

`ResolveShapedRank` and `ResolveShapedDim` in `compiler/src/iree/compiler/Dialect/Flow/IR/FlowOpFolders.cpp` ask for the rank or a dimension of the type without checking `hasRank()`. They are registered as canonicalization patterns of `flow.tensor.reshape`, so every canonicalization uses them on all `tensor.rank` and `tensor.dim` ops once the Flow dialect is loaded.

As a local experiment I let both patterns fail to match when the type is unranked. `iree-opt` then leaves the ops alone, and `iree-compile` gives an error instead of an assertion:

```
error: 'flow.dispatch.workgroups' op I/O type 'tensor<?xindex>' is invalid: index types must not cross the dispatch boundary
```

This message is not about the unranked tensor, so an explicit check may be better. The tests in `Dialect/Flow`, `InputConversion`, `GlobalOptimization` and `DispatchCreation` give the same result with this change.

I found this with an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to draft this report. I ran the commands above and reviewed the text myself.
