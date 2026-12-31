> **Draft note (delete before filing).** F178, high priority; moved up from the mid-priority list on
> 2026-12-22 because IREE runs the pattern in a production pass (`iree-llvmcpu-virtual-vector-lowering`), and the wrong result was shown by execution on emulated SVE. No producer of `vector<[1]xf32>` writes was found.
> Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)). Run again on `main` @ `d2441c0cada6` on 2026-12-25; the report has that commit now.

# [fuzzer-found][mlir][vector] RewriteScalarWrite turns a transfer_write of vector<[1]xf32> into a one-element memref.store, ignoring that the vector is scalable (wrong result)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux; the execution below was on `aarch64` (QEMU with SVE)

## Reproducer

`repro.mlir`:
```mlir
func.func @write_scalable_one(%m: memref<?xf32>, %v: vector<[1]xf32>, %i: index) {
  vector.transfer_write %v, %m[%i] {in_bounds = [true]} : vector<[1]xf32>, memref<?xf32>
  return
}
```

Commands:
```console
$ mlir-opt repro.mlir -o /dev/null && echo verifies
$ mlir-opt repro.mlir --test-scalar-vector-transfer-lowering
```

I ran these commands on the commit above.

**Where the pattern runs.** Upstream registers `populateScalarVectorTransferLoweringPatterns` only in the test pass
above. IREE runs it in production: `iree-llvmcpu-virtual-vector-lowering` (CPU codegen) rewrites the same input in the
same way (checked with IREE `89ece87b` on 2026-12-11).

## Expected behaviour

`vector<[1]xf32>` holds `vscale` elements, so the write must store `vscale` elements. The pattern should only fire for
fixed-size one-element vectors (or produce a vector store for the scalable case).

## Actual behaviour

The write becomes a store of the first element only:

```console
$ mlir-opt repro.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt repro.mlir --test-scalar-vector-transfer-lowering
module {
  func.func @write_scalable_one(%arg0: memref<?xf32>, %arg1: vector<[1]xf32>, %arg2: index) {
    %0 = vector.extract %arg1[0] : f32 from vector<[1]xf32>
    memref.store %0, %arg0[%arg2] : memref<?xf32>
    return
  }
}
```

**Effect at run time.** A program that fills a `memref<?xf32>` of `vscale` zeros, writes a `vector<[1]xf32>` of ones
through this pattern and prints the memref was lowered with `-test-lower-to-llvm` and run with `mlir-runner` on
`aarch64` under `qemu-aarch64 -cpu max` with `setArmVLBits` (llvm-project `a3d2ef164f1e`, 2026-12-14; the pattern is
unchanged on the commit above):

| vector length | vscale | lowered directly (control) | with `-test-scalar-vector-transfer-lowering` |
|---|---|---|---|
| 128 bits | 1 | `[1]` | `[1]` |
| 256 bits | 2 | `[1, 1]` | `[1, 0]` |
| 512 bits | 4 | `[1, 1, 1, 1]` | `[1, 0, 0, 0]` |

Compile and run exit codes were 0 and stderr was empty in all six runs.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: Searched open and closed `llvm/llvm-project` issues and PRs for `RewriteScalarWrite`, `populateScalarVectorTransferLoweringPatterns`, `test-scalar-vector-transfer-lowering` and scalable `transfer_write` on 2026-12-19, and for `RewriteScalarWrite` again on 2026-12-25; no duplicate found. #240187 is a different bug in the same test pass (a read moved across a write).

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducer was run on the reported commit, and the output was copied from that run; the versions of the other runs are named above.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`RewriteScalarWrite` only checks that every dimension has size 1, which `[1]` satisfies:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/VectorTransferOpTransforms.cpp#L1121-L1148

**Possible fix direction (hypothesis):**

Return `failure()` when `vecType.isScalable()`.

</details>
