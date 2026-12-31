> **Draft note (delete before filing).** Draft, not filed. F383, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High: with `--iree-llvmcpu-enable-scalable-vectorization=true`, `iree-compile` fails on a small valid program (a matmul whose result is converted to `i4`) for AArch64 with SVE, and an IREE pass writes the op that breaks it. What speaks against it: that option is off by default, the program is hand-written, and upstream uses these patterns only in test passes.
> The store that is too short was read from the output. It was not executed: the cast that is left does not translate to LLVM IR.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][vector] Narrow type emulation treats scalable vectors as fixed-length vectors (vector.store writes too few bytes; vector.maskedstore and vector.maskedload give invalid IR)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`store.mlir`:
```mlir
func.func @vector_store_i4(%arg0: vector<[4]xi4>, %arg1: index, %arg2: index) {
    %0 = memref.alloc() : memref<4x8xi4>
    %c0 = arith.constant 0 : index
    vector.store %arg0, %0[%arg1, %c0] :memref<4x8xi4>, vector<[4]xi4>
    return
}
```

`maskedstore.mlir`:
```mlir
func.func @vector_maskedstore_i4(
  %idx1: index,
  %idx2: index,
  %num_elements_to_store: index,
  %value: vector<[4]xi4>) {
    %0 = memref.alloc() : memref<3x8xi4>
    %mask = vector.create_mask %num_elements_to_store : vector<[4]xi1>
    vector.maskedstore %0[%idx1, %idx2], %mask, %value :
      memref<3x8xi4>, vector<[4]xi1>, vector<[4]xi4>
    return
}
```

Commands:
```console
$ mlir-opt store.mlir --test-emulate-narrow-int="arith-compute-bitwidth=1 memref-load-bitwidth=8"
$ mlir-opt maskedstore.mlir --test-emulate-narrow-int="arith-compute-bitwidth=1 memref-load-bitwidth=8"
```

These are `@vector_store_i4` and `@vector_maskedstore_i4` of `mlir/test/Dialect/Vector/vector-emulate-narrow-type.mlir`. I only changed the vector size from `8` to `[4]`. I ran the commands on the commit above.

**Where the patterns run.** Upstream I found these patterns in two test passes, `test-emulate-narrow-int` and `test-memref-flatten-and-vector-narrow-type-emulation`. IREE uses them in `iree-codegen-emulate-narrow-type`, which is in its CPU pipeline. For AArch64 with SVE, this program does not compile with `--iree-llvmcpu-enable-scalable-vectorization=true` (off by default):

`program.mlir`:
```mlir
func.func @matmul_i4(%a: tensor<64x128xf32>, %b: tensor<128x256xf32>) -> tensor<64x256xi4> {
  %z = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<64x256xf32>
  %f = linalg.fill ins(%z : f32) outs(%e : tensor<64x256xf32>) -> tensor<64x256xf32>
  %m = linalg.matmul ins(%a, %b : tensor<64x128xf32>, tensor<128x256xf32>) outs(%f : tensor<64x256xf32>) -> tensor<64x256xf32>
  %e4 = tensor.empty() : tensor<64x256xi4>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%m : tensor<64x256xf32>) outs(%e4 : tensor<64x256xi4>) {
  ^bb0(%x: f32, %o: i4):
    %y = arith.fptosi %x : f32 to i4
    linalg.yield %y : i4
  } -> tensor<64x256xi4>
  return %0 : tensor<64x256xi4>
}
```

```console
$ iree-compile program.mlir --iree-hal-target-device=local --iree-hal-local-target-device-backends=llvm-cpu --iree-llvmcpu-target-triple=aarch64-none-linux-gnu --iree-llvmcpu-target-cpu-features=+sve,+v9a --iree-llvmcpu-enable-scalable-vectorization=true -o /dev/null
program.mlir:9:10: error: 'arith.select' op failed to verify that all of {true_value, false_value, result} have same type
```

I ran this with IREE `d7527a5cff72`, which has its own version of LLVM. The program compiles without that option, and it compiles with it if the result has `i8` elements.

## Expected behaviour

`vector<[4]xi4>` has `4 * vscale` elements, so the store has to write `2 * vscale` bytes:

```mlir
%1 = vector.bitcast %arg0 : vector<[4]xi4> to vector<[2]xi8>
vector.store %1, %alloc[%0] : memref<16xi8>, vector<[2]xi8>
```

The same holds for the masked store. Where a scalable vector is not supported, the pattern should not match.

## Actual behaviour

The pass succeeds, and the new store always writes 2 bytes, whatever `vscale` is:

```mlir
%1 = vector.bitcast %arg0 : vector<[4]xi4> to vector<2xi8>
vector.store %1, %alloc[%0] : memref<16xi8>, vector<2xi8>
```

With `vscale` = 2, `%arg1` = 0 and the values 1 to 8, the bytes should be `21 43 65 87`. The type of the new store covers only 2 of these 4 bytes. The verifier of `vector.bitcast` accepts the cast, because it compares only the base sizes. After the lowering to the LLVM dialect, `mlir-translate --mlir-to-llvmir` asserts on it (``Assertion `castIsValid(op, S, Ty) && "Invalid cast!"' failed``).

The masked store gives invalid IR:

```
maskedstore.mlir:8:5: error: 'arith.select' op failed to verify that all of {true_value, false_value, result} have same type
maskedstore.mlir:8:5: note: see current operation: %14 = "arith.select"(%1, %arg3, %13) : (vector<[4]xi1>, vector<[4]xi4>, vector<4xi4>) -> vector<4xi4>
```

The same change to the other tests in that directory gives:

| Upstream test, with `[4]` | Result |
|---|---|
| `@vector_maskedload_i4` | the same error at `arith.select` |
| `@vector_store_i2_const_index_two_partial_stores` | `'vector.extract_strided_slice' op expected result type to be 'vector<[1]xi2>'` |
| `@vector_load_i4`, `@vector_transfer_read_i4` | `failed to legalize unresolved source materialization from ('vector<4xi4>') to ('vector<[4]xi4>')` |

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ConvertVectorStore`, `emulate narrow type vector.store scalable`, `VectorEmulateNarrowType scalable`, `test-emulate-narrow-int scalable`, `narrow type emulation scalable vector`, `ConvertVectorMaskedStore scalable` on 2026-12-25; no report of this bug found.
- PR #242481 (merged) fixed the same kind of mistake in `FlattenMultiReduction`.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`ConvertVectorStore` checks only the rank. It takes `getNumElements()`, which is 4 for `vector<[4]xi4>`, and builds a fixed-length type from it:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/VectorEmulateNarrowType.cpp#L576-L610

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/VectorEmulateNarrowType.cpp#L704-L713

The patterns for `vector.maskedstore`, `vector.load`, `vector.maskedload` and `vector.transfer_read` in the same file do the same:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/VectorEmulateNarrowType.cpp#L950-L969

In the IREE compile, `iree-codegen-vector-transfer-lowering` turns a `vector.transfer_write` into eight `vector.maskedstore` ops of `vector<[8]xi4>`, and `iree-codegen-emulate-narrow-type` fails on them. With `--iree-llvmcpu-vector-pproc-strategy=peel` in addition there are also eight `vector.store` ops of `vector<[8]xi4>`. All eight become stores of `vector<4xi8>`.

**Possible fix direction (not tried):**

Keep the scalable flag in the new types when the base size fills whole container elements. If the base size is divisible, the real size is, too. I wrote the expected store above by hand; it goes through `mlir-translate`. The path for stores that start inside of a byte should reject scalable vectors.

</details>
