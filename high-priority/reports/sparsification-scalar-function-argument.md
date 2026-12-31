> **Draft note (delete before filing).** Draft, not filed. F472, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 1: `--sparsifier` fails on a valid, ordinary program, and existing code writes such an op: torch-mlir, for a tensor times a scalar argument. Against it: the function in the torch dialect was written by hand, and the output of `torch-mlir-opt` was given to `mlir-opt` by hand with the passes of torch-mlir's RefBackend; its Python pipeline was not run. A build without assertions was not run.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][sparse] Sparsification asserts if the body of a linalg.generic uses a scalar function argument that comes late in the argument list

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux
- torch-mlir run (second example): `9a0121c40073`

## Reproducer

`main.mlir`:
```mlir
#SV = #sparse_tensor.encoding<{ map = (d0) -> (d0 : compressed) }>

#trait2 = {
  indexing_maps = [
    affine_map<(i) -> (i)>,  // a
    affine_map<(i) -> (i)>,  // b
    affine_map<(i) -> (i)>   // x (out)
  ],
  iterator_types = ["parallel"],
  doc = "x(i) = a(i) * c + b(i) * d"
}

func.func @two_way_inv(%arga: tensor<16xf32, #SV>, %argb: tensor<16xf32, #SV>, %argx: tensor<16xf32>, %argc: f32, %argd: f32) -> tensor<16xf32> {
  %0 = linalg.generic #trait2
    ins(%arga, %argb: tensor<16xf32, #SV>, tensor<16xf32, #SV>)
    outs(%argx: tensor<16xf32>) {
      ^bb(%a: f32, %b: f32, %x: f32):
        %0 = arith.mulf %a, %argc : f32
        %1 = arith.mulf %b, %argd : f32
        %2 = arith.addf %0, %1 : f32
        linalg.yield %2 : f32
  } -> tensor<16xf32>
  return %0 : tensor<16xf32>
}
```

Commands:
```console
$ mlir-opt main.mlir --sparsification-and-bufferization
$ mlir-opt main.mlir --sparsifier
```

This is `@two_way_inv` of `mlir/test/Dialect/SparseTensor/sparse_1d.mlir` with a second scalar, and with both scalars after the tensors. I ran the commands on the commit above.

## Expected behaviour

The op is sparsified, as it is when the scalars come first. If only the signature is changed to

```mlir
func.func @two_way_inv(%argc: f32, %argd: f32, %arga: tensor<16xf32, #SV>, %argb: tensor<16xf32, #SV>, %argx: tensor<16xf32>) -> tensor<16xf32> {
```

both commands succeed. Scalars from outside are meant to work: `sparse_scalars.mlir` tests one ("scalar argument from outside block").

## Actual behaviour

Both commands abort:

```
Merger.h:244: TensorId mlir::sparse_tensor::Merger::makeTensorId(unsigned int) const: Assertion `isValidTensorId(t)' failed.
```

torch-mlir writes such an op. For `y + (n * A) @ x`, with `A` in CSR format, this function

```mlir
#CSR = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed), posWidth = 64, crdWidth = 64 }>
func.func @main(%A: !torch.vtensor<[64,64],f32,#CSR>, %x: !torch.vtensor<[64],f32>, %y: !torch.vtensor<[64],f32>, %n: !torch.int) -> !torch.vtensor<[64],f32> {
  %int1 = torch.constant.int 1
  %0 = torch.aten.mul.Scalar %A, %n : !torch.vtensor<[64,64],f32,#CSR>, !torch.int -> !torch.vtensor<[64,64],f32,#CSR>
  %1 = torch.aten.mv %0, %x : !torch.vtensor<[64,64],f32,#CSR>, !torch.vtensor<[64],f32> -> !torch.vtensor<[64],f32>
  %2 = torch.aten.add.Tensor %1, %y, %int1 : !torch.vtensor<[64],f32>, !torch.vtensor<[64],f32>, !torch.int -> !torch.vtensor<[64],f32>
  return %2 : !torch.vtensor<[64],f32>
}
```

is lowered by

```console
$ torch-mlir-opt torch.mlir --pass-pipeline="builtin.module(func.func(torch-decompose-complex-ops),torch-backend-to-linalg-on-tensors-backend-pipeline)"
```

to a module with a `linalg.generic` that has one input and uses `%arg3` in its body:

```mlir
    ^bb0(%in: f32, %out: f32):
      %6 = arith.sitofp %arg3 : i64 to f32
      %7 = arith.mulf %in, %6 : f32
      linalg.yield %7 : f32
```

`mlir-opt --sparsification-and-bufferization` gives the same assertion on that module, and it succeeds if `%n` is the first argument. torch-mlir's RefBackend runs this pass for modules with sparse tensors. I wrote the torch function by hand and gave the output of `torch-mlir-opt` to `mlir-opt`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `isValidTensorId`, `makeTensorId`, `Merger buildTensorExp`, `buildTensorExp block argument`, `Merger.cpp crash`, `sparsification crash function argument linalg.generic body invariant`, `sparsifier function argument scalar multiply crash` on 2026-12-28; no report of this bug found.
- #91183 (fixed by PR #184597) was a crash for a sparse operand that is used inside the block of a `sparse_tensor.unary`. It is not the same bug.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`Merger::buildTensorExp` turns the number of any block argument into a tensor id before it asks if the argument belongs to the `linalg.generic`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SparseTensor/Utils/Merger.cpp#L1296-L1312

`makeTensorId` asserts that the id is smaller than the number of tensors, which is the number of operands plus one synthetic tensor:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/SparseTensor/Utils/Merger.h#L242-L246

In `main.mlir` there are 4 tensors, and `%argd` is argument number 4 of the function. From reading, the id of an argument of the function is not used afterwards, and without assertions this check is compiled out. I did not test such a build.

**Possible fix direction (not tried):**

Move the call of `makeTensorId` into the `if` that checks the owner of the argument.

</details>
