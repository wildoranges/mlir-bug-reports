> Draft, not filed. I do not plan to file it unless someone asks.

# [fuzzer-found][mlir] Five verifiers compute static sizes with unchecked int64 arithmetic and accept mismatched ops (amdgpu.fat_raw_buffer_cast, gpu.warp_execute_on_lane_0, memref.expand_shape/collapse_shape, sparse_tensor.concatenate, spirv.Tosa.Concat)

## LLVM version and environment

- Commit: `f4f536f5fc51d874a6815f5817f2976296295aaa` (2026-12-20)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

**About the input:** the sizes are only written in the types (nothing is allocated), and they are unrealistically
large: 2^59 to 2^63 elements along one dimension. No pass is run. No crash: in each case the verifier accepts an op
whose static sizes do not match, because a sum or product of sizes wraps around in `int64_t` to the expected value.
This is one pattern in five dialects, so I report it once; each op has its own function below.

`repro.mlir`:
```mlir
#CSR = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>

// amdgpu.fat_raw_buffer_cast: the suffix product of 2x(2^62)x4 is [2^64, 4, 1], which wraps to
// [0, 4, 1]: equal to the source strides, so the result is given the identity layout.
func.func @fat_raw_buffer_cast(%m: memref<2x4611686018427387904x4xf32, strided<[0, 4, 1], offset: 5>>) -> memref<2x4611686018427387904x4xf32, #amdgpu.address_space<fat_raw_buffer>> {
  %r = amdgpu.fat_raw_buffer_cast %m resetOffset : memref<2x4611686018427387904x4xf32, strided<[0, 4, 1], offset: 5>> to memref<2x4611686018427387904x4xf32, #amdgpu.address_space<fat_raw_buffer>>
  return %r : memref<2x4611686018427387904x4xf32, #amdgpu.address_space<fat_raw_buffer>>
}

// gpu.warp_execute_on_lane_0: the distribution scales are 32 and 2^59 + 1; their product wraps to 32.
func.func @warp_execute_on_lane_0(%laneid: index, %v: vector<1x1xf32>) {
  gpu.warp_execute_on_lane_0(%laneid)[32] args(%v : vector<1x1xf32>) {
  ^bb0(%arg: vector<32x576460752303423489xf32>):
    gpu.yield
  }
  return
}

// memref.expand_shape / memref.collapse_shape: the group size 32 * (2^59 + 1) wraps to 32.
func.func @expand_shape(%m: memref<32xf32>) -> memref<32x576460752303423489xf32> {
  %r = memref.expand_shape %m [[0, 1]] output_shape [32, 576460752303423489] : memref<32xf32> into memref<32x576460752303423489xf32>
  return %r : memref<32x576460752303423489xf32>
}
func.func @collapse_shape(%m: memref<32x576460752303423489xf32>) -> memref<32xf32> {
  %r = memref.collapse_shape %m [[0, 1]] : memref<32x576460752303423489xf32> into memref<32xf32>
  return %r : memref<32xf32>
}

// sparse_tensor.concatenate: (2^63 - 1) + (2^63 - 1) + 7 wraps to 5.
func.func @sparse_concatenate(%a: tensor<9223372036854775807x2xf32, #CSR>, %b: tensor<9223372036854775807x2xf32, #CSR>, %c: tensor<7x2xf32, #CSR>) -> tensor<5x2xf32, #CSR> {
  %r = sparse_tensor.concatenate %a, %b, %c dimension = 0 : tensor<9223372036854775807x2xf32, #CSR>, tensor<9223372036854775807x2xf32, #CSR>, tensor<7x2xf32, #CSR> to tensor<5x2xf32, #CSR>
  return %r : tensor<5x2xf32, #CSR>
}

// spirv.Tosa.Concat: the same sum, (2^63 - 1) + (2^63 - 1) + 7 wraps to 5.
spirv.ARM.Graph @spirv_tosa_concat(%a: !spirv.arm.tensor<9223372036854775807x2xi8>, %b: !spirv.arm.tensor<9223372036854775807x2xi8>, %c: !spirv.arm.tensor<7x2xi8>) -> (!spirv.arm.tensor<5x2xi8>) {
  %r = spirv.Tosa.Concat axis = 0, %a, %b, %c : !spirv.arm.tensor<9223372036854775807x2xi8>, !spirv.arm.tensor<9223372036854775807x2xi8>, !spirv.arm.tensor<7x2xi8> -> !spirv.arm.tensor<5x2xi8>
  spirv.ARM.GraphOutputs %r : !spirv.arm.tensor<5x2xi8>
}
```

`controls.mlir` changes one size per op, so that the wrapped value no longer matches:
```mlir
// Same ops, one size changed so that the wrapped value no longer matches.
func.func @fat_raw_buffer_cast(%m: memref<2x4611686018427387904x4xf32, strided<[1, 4, 1], offset: 5>>) -> memref<2x4611686018427387904x4xf32, #amdgpu.address_space<fat_raw_buffer>> {
  %r = amdgpu.fat_raw_buffer_cast %m resetOffset : memref<2x4611686018427387904x4xf32, strided<[1, 4, 1], offset: 5>> to memref<2x4611686018427387904x4xf32, #amdgpu.address_space<fat_raw_buffer>>
  return %r : memref<2x4611686018427387904x4xf32, #amdgpu.address_space<fat_raw_buffer>>
}

// -----

func.func @warp_execute_on_lane_0(%laneid: index, %v: vector<1x1xf32>) {
  gpu.warp_execute_on_lane_0(%laneid)[32] args(%v : vector<1x1xf32>) {
  ^bb0(%arg: vector<32x576460752303423488xf32>):
    gpu.yield
  }
  return
}

// -----

func.func @expand_shape(%m: memref<32xf32>) -> memref<32x576460752303423488xf32> {
  %r = memref.expand_shape %m [[0, 1]] output_shape [32, 576460752303423488] : memref<32xf32> into memref<32x576460752303423488xf32>
  return %r : memref<32x576460752303423488xf32>
}

// -----

func.func @collapse_shape(%m: memref<32x576460752303423488xf32>) -> memref<32xf32> {
  %r = memref.collapse_shape %m [[0, 1]] : memref<32x576460752303423488xf32> into memref<32xf32>
  return %r : memref<32xf32>
}

// -----

#CSR = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>
func.func @sparse_concatenate(%a: tensor<9223372036854775807x2xf32, #CSR>, %b: tensor<9223372036854775807x2xf32, #CSR>, %c: tensor<8x2xf32, #CSR>) -> tensor<5x2xf32, #CSR> {
  %r = sparse_tensor.concatenate %a, %b, %c dimension = 0 : tensor<9223372036854775807x2xf32, #CSR>, tensor<9223372036854775807x2xf32, #CSR>, tensor<8x2xf32, #CSR> to tensor<5x2xf32, #CSR>
  return %r : tensor<5x2xf32, #CSR>
}

// -----

spirv.ARM.Graph @spirv_tosa_concat(%a: !spirv.arm.tensor<9223372036854775807x2xi8>, %b: !spirv.arm.tensor<9223372036854775807x2xi8>, %c: !spirv.arm.tensor<8x2xi8>) -> (!spirv.arm.tensor<5x2xi8>) {
  %r = spirv.Tosa.Concat axis = 0, %a, %b, %c : !spirv.arm.tensor<9223372036854775807x2xi8>, !spirv.arm.tensor<9223372036854775807x2xi8>, !spirv.arm.tensor<8x2xi8> -> !spirv.arm.tensor<5x2xi8>
  spirv.ARM.GraphOutputs %r : !spirv.arm.tensor<5x2xi8>
}
```

Commands:
```console
$ mlir-opt repro.mlir -o /dev/null && echo verifies
$ mlir-opt controls.mlir -split-input-file -o /dev/null
```

I ran these commands on the commit above.

## Expected behaviour

The verifier of each op should reject `repro.mlir`, as it rejects `controls.mlir`: the sizes do not match, and the
sum or product that is supposed to match does not fit in `int64_t`.

## Actual behaviour

All six ops in `repro.mlir` verify, and each control is rejected (the error messages show the wrapped values, e.g.
`reassociation group size (0)` for 32 · 2^59):

```console
$ mlir-opt repro.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt controls.mlir -split-input-file -o /dev/null
controls.mlir:3:8: error: 'amdgpu.fat_raw_buffer_cast' op expected result type to be 'memref<2x4611686018427387904x4xf32, strided<[1, 4, 1]>, #amdgpu.address_space<fat_raw_buffer>>' but got 'memref<2x4611686018427387904x4xf32, #amdgpu.address_space<fat_raw_buffer>>'
controls.mlir:10:3: error: 'gpu.warp_execute_on_lane_0' op incompatible distribution dimensions from 'vector<32x576460752303423488xf32>' to 'vector<1x1xf32>' with warp size = 32
controls.mlir:20:8: error: 'memref.expand_shape' op collapsed dim size (32) must equal reassociation group size (0)
controls.mlir:27:8: error: 'memref.collapse_shape' op collapsed dim size (32) must equal reassociation group size (0)
controls.mlir:35:8: error: The concatenation dimension of the output tensor should be the sum of all the concatenation dimensions of the input tensors.
controls.mlir:42:8: error: 'spirv.Tosa.Concat' op failed to verify that shape of output must match the concatenation of input1 along axis
$ echo $?
1
```

| op | computation (where) | value in `repro.mlir` |
|---|---|---|
| `amdgpu.fat_raw_buffer_cast` | suffix product of the shape, to decide whether `resetOffset` gives the identity layout (`getFatRawBufferTypeLike`, `computeSuffixProduct`) | `[2^64, 4, 1]` wraps to `[0, 4, 1]`, equal to the source strides, so the result is inferred to have the identity layout |
| `gpu.warp_execute_on_lane_0` | product of the per-dimension distribution scales (`verifyDistributedType`) | 32 · (2^59 + 1) wraps to 32, the warp size |
| `memref.expand_shape`, `memref.collapse_shape` | product of a reassociation group (`verifyCollapsedShape`) | 32 · (2^59 + 1) wraps to 32 |
| `sparse_tensor.concatenate` | sum along the concatenation dimension (`ConcatenateOp::verify`) | (2^63 − 1) + (2^63 − 1) + 7 wraps to 5 |
| `spirv.Tosa.Concat` | sum along the axis (`verifyConcatOutputShape`) | the same sum, 5 |

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: Searched open and closed `llvm/llvm-project` issues and PRs on 2026-12-20 for each op name (`fat_raw_buffer_cast`, `FatRawBufferCastOp`, `warp_execute_on_lane_0 verifier`, `WarpExecuteOnLane0Op verify`, `memref.expand_shape verifier`, `memref.collapse_shape verifier`, `sparse_tensor.concatenate`, `spirv.Tosa.Concat`, `SPIRVTosaOps`), the functions (`computeSuffixProduct`, `verifyDistributedType`, `verifyCollapsedShape`), the diagnostics (`"incompatible distribution dimensions"`, `"must equal reassociation group size"`, `"sum of all the concatenation dimensions"`, `"shape of output must match the concatenation"`), and `overflow` together with each op name; no duplicate found.
- Same class, fixed elsewhere: PR #222117 (`tensor.expand_shape`/`collapse_shape` verifier: `tryGetNumElements` and `number of elements exceeds the int64 range`) and PR #220898 (LLVM dialect: saturating vector bit-width computation). Still open: #236718 (`CollapseShapeOp::inferCollapsedType` during canonicalization).

## AI Declaration

This testcase was generated by an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

Each verifier multiplies or adds static sizes in `int64_t` and compares the result with another size, without checking
for overflow (signed overflow is undefined behaviour in C++; in this build it wraps).

`amdgpu.fat_raw_buffer_cast` (inference added in PR #149867): `computeSuffixProduct` of a static shape, compared with
the source strides:

https://github.com/llvm/llvm-project/blob/f4f536f5fc51d874a6815f5817f2976296295aaa/mlir/lib/Dialect/AMDGPU/IR/AMDGPUOps.cpp#L103-L112

https://github.com/llvm/llvm-project/blob/f4f536f5fc51d874a6815f5817f2976296295aaa/mlir/lib/Dialect/Utils/IndexingUtils.cpp#L21-L30

`gpu.warp_execute_on_lane_0`, for block arguments and for yielded values (`WarpExecuteOnLane0Op::verify` calls it for
both):

https://github.com/llvm/llvm-project/blob/f4f536f5fc51d874a6815f5817f2976296295aaa/mlir/lib/Dialect/GPU/IR/GPUDialect.cpp#L2449-L2465

`memref.expand_shape` and `memref.collapse_shape` (`verifyCollapsedShape`, called at `MemRefOps.cpp:2665` and `:2933`):

https://github.com/llvm/llvm-project/blob/f4f536f5fc51d874a6815f5817f2976296295aaa/mlir/lib/Dialect/MemRef/IR/MemRefOps.cpp#L2473-L2483

`sparse_tensor.concatenate`:

https://github.com/llvm/llvm-project/blob/f4f536f5fc51d874a6815f5817f2976296295aaa/mlir/lib/Dialect/SparseTensor/IR/SparseTensorDialect.cpp#L1925-L1933

`spirv.Tosa.Concat` (added in PR #187714):

https://github.com/llvm/llvm-project/blob/f4f536f5fc51d874a6815f5817f2976296295aaa/mlir/lib/Dialect/SPIRV/IR/SPIRVTosaOps.cpp#L311-L322

In `spirv.Tosa.Concat` a sum that wraps to exactly `INT64_MIN` is moreover taken for `kDynamic`, which skips the
comparison altogether: two inputs of size 2^62 concatenated into a result of size 7 also verify (`spirv-2p63.mlir`):

```mlir
spirv.ARM.Graph @spirv_tosa_concat(%a: !spirv.arm.tensor<4611686018427387904x2xi8>, %b: !spirv.arm.tensor<4611686018427387904x2xi8>) -> (!spirv.arm.tensor<7x2xi8>) {
  %r = spirv.Tosa.Concat axis = 0, %a, %b : !spirv.arm.tensor<4611686018427387904x2xi8>, !spirv.arm.tensor<4611686018427387904x2xi8> -> !spirv.arm.tensor<7x2xi8>
  spirv.ARM.GraphOutputs %r : !spirv.arm.tensor<7x2xi8>
}
```

```console
$ mlir-opt spirv-2p63.mlir -o /dev/null && echo verifies
verifies
```

`tosa.concat` has the same unchecked sum, in its verifier and in its shape inference. When the sum wraps to a negative
value, the verifier skips the comparison (`axisSum >= 0`), so any static result size is accepted:

https://github.com/llvm/llvm-project/blob/f4f536f5fc51d874a6815f5817f2976296295aaa/mlir/lib/Dialect/Tosa/IR/TosaOps.cpp#L1860-L1876

```mlir
func.func @c(%a: tensor<4611686018427387904x2xf32>, %b: tensor<4611686018427387904x2xf32>) -> tensor<7x2xf32> {
  %0 = tosa.concat %a, %b axis(0) : (tensor<4611686018427387904x2xf32>, tensor<4611686018427387904x2xf32>) -> tensor<7x2xf32>
  return %0 : tensor<7x2xf32>
}
```

```console
$ mlir-opt tosa-concat.mlir -o /dev/null && echo verifies
verifies
```

**Possible fix direction (hypothesis):**

Use checked arithmetic (`llvm::MulOverflow`/`llvm::AddOverflow`, or `ShapedType::tryGetNumElements` where the product
is an element count) and reject the op when the value does not fit, as PR #222117 did for the tensor reshape
verifiers. For `fat_raw_buffer_cast`, the overflow happens inside the shared `computeSuffixProduct` helper, so the
caller would need to check that the shape's element count fits before using it.

</details>
