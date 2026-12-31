> **Draft note (delete before filing).** Draft, not filed. F424, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 1: `--sparsifier` compiles a valid program to one that writes out of bounds, shown by execution. Against it: `enable-runtime-library=false` is not the default (115 files of the upstream integration tests use it), and the program is hand-written.

# [fuzzer-found][mlir][sparse] Inserting into an assembled or reshaped sparse tensor without entries writes out of bounds: sparse_tensor.push_back doubles a capacity of 0

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`insert.mlir` assembles a sparse vector from arrays with no entries and inserts 31 elements:
```mlir
#SV = #sparse_tensor.encoding<{ map = (d0) -> (d0 : compressed) }>
func.func @assemble_and_insert(%entries: index) -> tensor<32xf64, #SV> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c32 = arith.constant 32 : index
  %v = arith.constant 7.0 : f64
  %positions = tensor.from_elements %c0, %entries : tensor<2xindex>
  %e0 = tensor.empty(%entries) : tensor<?xindex>
  %coordinates = linalg.fill ins(%c0 : index) outs(%e0 : tensor<?xindex>) -> tensor<?xindex>
  %e1 = tensor.empty(%entries) : tensor<?xf64>
  %values = linalg.fill ins(%v : f64) outs(%e1 : tensor<?xf64>) -> tensor<?xf64>
  %vector = sparse_tensor.assemble (%positions, %coordinates), %values : (tensor<2xindex>, tensor<?xindex>), tensor<?xf64> to tensor<32xf64, #SV>
  %filled = scf.for %i = %c1 to %c32 step %c1 iter_args(%t = %vector) -> tensor<32xf64, #SV> {
    %u = tensor.insert %v into %t[%i] : tensor<32xf64, #SV>
    scf.yield %u : tensor<32xf64, #SV>
  }
  %r = sparse_tensor.load %filled hasInserts : tensor<32xf64, #SV>
  return %r : tensor<32xf64, #SV>
}
func.func @main() {
  %entries = arith.constant 0 : index
  %r = call @assemble_and_insert(%entries) : (index) -> tensor<32xf64, #SV>
  sparse_tensor.print %r : tensor<32xf64, #SV>
  return
}
```

Command:
```console
$ mlir-opt insert.mlir --sparsifier="enable-runtime-library=false" | mlir-runner -e main -entry-point-result=void -shared-libs=$LIB/libmlir_runner_utils.so,$LIB/libmlir_c_runner_utils.so
```

The rewrite on its own shows it with `@sparse_push_back` of `mlir/test/Dialect/SparseTensor/buffer_rewriting.mlir`, unchanged (`push-back.mlir`):
```mlir
func.func @sparse_push_back(%arg0: index, %arg1: memref<?xf64>, %arg2: f64) -> (memref<?xf64>, index) {
  %0:2 = sparse_tensor.push_back %arg0, %arg1, %arg2 : index, memref<?xf64>, f64
  return %0#0, %0#1 : memref<?xf64>, index
}
```

```console
$ mlir-opt push-back.mlir --sparse-buffer-rewrite
```

I ran the commands on the commit above.

## Expected behaviour

The program prints the 31 entries and ends. It does so when the arrays hold one entry (`%entries` is 1, and there are 32 entries then). A vector from `tensor.empty()`, which has no entries either, is filled correctly: its buffers start with room.

`sparse_tensor.push_back` is documented to reallocate a full buffer before it stores, "similar to std::vector push_back". A buffer of capacity 0 and size 0 is full.

## Actual behaviour

The heap is corrupted. The program crashes or hangs in the C library, and what it prints differs from run to run, for example `corrupted size vs. prev_size`. In one of three runs a coordinate that it had printed before that was wrong as well (95546192859744 in place of 16).

With index checks (the passes of the sparsifier one by one, and `--generate-runtime-verification`) it stops at the first store:

```console
$ mlir-opt insert.mlir --sparsification-and-bufferization --sparse-storage-specifier-to-llvm --expand-realloc --convert-linalg-to-loops --generate-runtime-verification --convert-scf-to-cf --expand-strided-metadata --lower-affine --finalize-memref-to-llvm --convert-vector-to-llvm --convert-func-to-llvm --convert-arith-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts | mlir-runner -e main -entry-point-result=void -shared-libs=$LIB/libmlir_runner_utils.so,$LIB/libmlir_c_runner_utils.so
ERROR: Runtime op verification failed
memref.store %arg4, %20[%17] : memref<?xindex>
^ out-of-bounds access
Location: loc("insert.mlir":14:10)
```

`--sparse-buffer-rewrite` writes this for `push-back.mlir`; a `%dim` of 0 stays 0:

```mlir
    %dim = memref.dim %arg1, %c0 : memref<?xf64>
    %0 = arith.addi %arg0, %c1 : index
    %1 = arith.cmpi ugt, %0, %dim : index
    %2 = scf.if %1 -> (memref<?xf64>) {
      %3 = arith.muli %dim, %c2 : index
      %4 = memref.realloc %arg1(%3) : memref<?xf64> to memref<?xf64>
      scf.yield %4 : memref<?xf64>
    } else {
      scf.yield %arg1 : memref<?xf64>
    }
    memref.store %arg2, %2[%arg0] : memref<?xf64>
```

The form of `push_back` with a repeat count doubles the capacity in a loop until it is large enough. Starting from 0 that loop does not end: with a capacity of 0 and a count of 3 the program was still running after 5 seconds, and with a capacity of 1 it ends at once.

A second way to an empty buffer is `tensor.collapse_shape` of a sparse matrix without entries into a sparse vector; inserting into the result writes out of bounds in the same way. That rewrite passes the number of entries, 0, as the `size_hint` of `bufferization.alloc_tensor`, although the op documents that `size_hint` should not be less than 1.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `sparse_tensor.push_back`, `PushBackRewriter`, `sparse-buffer-rewrite`, `SparseBufferRewriting`, `push_back realloc capacity zero sparse_tensor`, `sparse_tensor insert empty tensor size_hint realloc out of bounds` on 2026-12-28; no report of this bug found.
- PR #201415 made `sparse_tensor.push_back` reject buffers without a strided layout. It does not touch the rewrite.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The new capacity is the old one times 2, in both forms:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SparseTensor/Transforms/SparseBufferRewriting.cpp#L1333-L1362

With `enable-runtime-library=false` the insertion code appends to the buffers of compressed and singleton levels with this op. `sparse_tensor.assemble` takes its arrays as the buffers of the tensor:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SparseTensor/Transforms/SparseTensorCodegen.cpp#L1334-L1352

**Possible fix direction (not tried):**

Take the maximum of the capacity and 1 before it is doubled, in both forms. The CHECK lines of `buffer_rewriting.mlir` would change.

</details>
