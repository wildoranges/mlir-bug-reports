> **Draft, not filed.** F391, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 3: a production pass gives a wrong result that was shown by execution. Condition 1 holds too: the whole `--sparsifier` pipeline gives wrong sizes for a valid tensor program.
> Against it: all programs are hand-written. One-Shot Bufferize writes the `memref.reshape`, but the `i32` shape and the unranked result stand in the `tensor.reshape` that it gets. No application was found that supplies that.
> File it as an issue of its own and link #77430 and PR #189238 (both open). They are about ranked results; the PR closes the issue and leaves this loop unchanged.
> F362 is another omission of the same loop (the address space of the shape).

# [fuzzer-found][mlir][memref] The lowering of memref.reshape to an unranked memref reads an i32 shape with i64 loads (wrong sizes)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`reshape.mlir`:
```mlir
func.func private @printMemrefShapeF32(memref<*xf32>) attributes { llvm.emit_c_interface }
func.func @main() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2idx = arith.constant 2 : index
  %input = memref.alloc() : memref<2x3xf32>
  %storage = memref.alloc() : memref<3xi32>
  %zero = arith.constant 0 : i32
  memref.store %zero, %storage[%c2idx] : memref<3xi32>
  %shape = memref.reinterpret_cast %storage to offset: [0], sizes: [2], strides: [1] : memref<3xi32> to memref<2xi32>
  %c3 = arith.constant 3 : i32
  %c2 = arith.constant 2 : i32
  memref.store %c3, %shape[%c0] : memref<2xi32>
  memref.store %c2, %shape[%c1] : memref<2xi32>
  %dyn_size_shape = memref.cast %shape : memref<2xi32> to memref<?xi32>
  %output = memref.reshape %input(%dyn_size_shape) : (memref<2x3xf32>, memref<?xi32>) -> memref<*xf32>
  call @printMemrefShapeF32(%output) : (memref<*xf32>) -> ()
  return
}
```

Command:
```console
$ mlir-opt reshape.mlir --pass-pipeline='builtin.module(finalize-memref-to-llvm,convert-func-to-llvm,convert-arith-to-llvm,reconcile-unrealized-casts)' | mlir-runner -e main -entry-point-result=void -shared-libs=$LLVM_BUILD/lib/libmlir_runner_utils.so,$LLVM_BUILD/lib/libmlir_c_runner_utils.so
```

The third `i32` in `%storage` is only there so that no read leaves the allocation. I ran the command on the commit above, on a little-endian machine.

The description of `memref.reshape` has an example with these types: `(memref<?xf32>, memref<?xi32>) -> memref<*xf32>`.

## Expected behaviour

The shape is [3, 2]. If it is stored as `i64` instead of `i32`, the program prints (the address is left out)

```
rank = 2 offset = 0 sizes = [3, 2] strides = [2, 1]
```

## Actual behaviour

```
rank = 2 offset = 0 sizes = [8589934595, 2] strides = [2, 1]
```

8589934595 is 3 + 2 * 2^32: the two `i32` values were read as one `i64`. Without the third `i32`, the load of the last size reads 4 bytes behind the allocation.

`mlir-opt --finalize-memref-to-llvm` prints for the loop that copies the sizes:

```mlir
    %31 = llvm.getelementptr %24[%27] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %32 = llvm.load %31 : !llvm.ptr -> i64
```

(This is the output for `@memref_reshape` of `mlir/test/Conversion/MemRefToLLVM/convert-dynamic-memref-ops.mlir` with a shape of type `memref<?xi32>`.)

The whole `--sparsifier` pipeline gives the same wrong sizes for a program with tensors. One-Shot Bufferize turns the `tensor.reshape` into the `memref.reshape`:

```mlir
func.func private @printMemrefShapeF32(tensor<*xf32>) attributes { llvm.emit_c_interface }
func.func @main() {
  %input = arith.constant dense<1.0> : tensor<2x3xf32>
  %storage = arith.constant dense<[3, 2, 0]> : tensor<3xi32>
  %shape = tensor.extract_slice %storage[0] [2] [1] : tensor<3xi32> to tensor<2xi32>
  %dyn_size_shape = tensor.cast %shape : tensor<2xi32> to tensor<?xi32>
  %output = tensor.reshape %input(%dyn_size_shape) : (tensor<2x3xf32>, tensor<?xi32>) -> tensor<*xf32>
  call @printMemrefShapeF32(%output) : (tensor<*xf32>) -> ()
  return
}
```

```console
$ mlir-opt tensor.mlir --sparsifier | mlir-runner -e main -entry-point-result=void -shared-libs=$LLVM_BUILD/lib/libmlir_runner_utils.so,$LLVM_BUILD/lib/libmlir_c_runner_utils.so
```

With an `i64` shape, this program prints `[3, 2]` too.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `memref.reshape i32 shape`, `memref.reshape unranked shape i32 llvm`, `MemRefReshapeOpLowering`, `memref.reshape unranked wrong size`, `tensor.reshape i32 shape unranked bufferize`, `memref.reshape miscompile` on 2026-12-25; no report of this bug found.
- #77430 (open) is about an `i32` shape with a ranked result: the lowering leaves a `builtin.unrealized_conversion_cast` behind. PR #189238 (open) fixes that with `llvm.zext`. It does not change the loop for unranked results, so this bug stays when the PR is merged and #77430 is closed.
- PR #192644 (open, marked "do not merge") changes the offset of the shape in the same loop, not the width of the load.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The `llvm.getelementptr` uses the converted element type of the shape, but the `llvm.load` always uses the index type:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/MemRefToLLVM/MemRefToLLVM.cpp#L1699-L1705

**Possible fix direction:**

Load the converted element type and extend it to the index type, as PR #189238 does for ranked results. I have not tried it.

</details>
