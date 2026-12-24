> **Draft note (delete before filing).** F248, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 2: the input is the upstream regression test of #131528. That issue was filed by banach-space, who takes part in the campaign thread. Upstream the pattern is only registered by the test pass; IREE uses it with `assumeAligned`, which skips this path, so do not claim a production pass is affected. The first finding checked the mask and ran an edited output; `exec.mlir` is new.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][vector] Narrow type emulation masks out elements of an unaligned vector.store (the input of #131528 still stores wrong values)

## LLVM version and environment

- Commit: `4c1d8c919dca9542fa703245445f8c8523a44d61` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`repro.mlir` stores four `i2` elements starting at element 1, like the input of #131528 and the regression test added for it:
```mlir
func.func @vector_store_i2_2d_const_nonzero_col(%arg0: vector<4xi2>) {
  %src = memref.alloc() : memref<3x4xi2>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  vector.store %arg0, %src[%c0, %c1] : memref<3x4xi2>, vector<4xi2>
  return
}
```

`exec.mlir` does the same store and prints the memory:
```mlir
func.func @main() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %m = memref.alloc() : memref<2x4xi2>
  %zeros = arith.constant dense<0> : vector<4xi2>
  vector.store %zeros, %m[%c0, %c0] : memref<2x4xi2>, vector<4xi2>
  vector.store %zeros, %m[%c1, %c0] : memref<2x4xi2>, vector<4xi2>
  // Elements 1 to 4 of the 8 (the input of #131528, with a value).
  %v = arith.constant dense<[1, 2, 3, 1]> : vector<4xi2>
  vector.store %v, %m[%c0, %c1] : memref<2x4xi2>, vector<4xi2>
  %r0 = vector.load %m[%c0, %c0] : memref<2x4xi2>, vector<4xi2>
  %r1 = vector.load %m[%c1, %c0] : memref<2x4xi2>, vector<4xi2>
  %w0 = arith.extui %r0 : vector<4xi2> to vector<4xi32>
  %w1 = arith.extui %r1 : vector<4xi2> to vector<4xi32>
  vector.print %w0 : vector<4xi32>
  vector.print %w1 : vector<4xi32>
  return
}
```

Command:
```console
$ mlir-opt repro.mlir --test-emulate-narrow-int="arith-compute-bitwidth=1 memref-load-bitwidth=8" --cse
```

I ran the commands shown here and below on the commit above.

## Expected behaviour

The first byte holds elements 0 to 3, and elements 1, 2 and 3 are stored, so its mask should be `[false, true, true, true]`. `exec.mlir` should print `( 0, 1, 2, 3 )` and `( 1, 0, 0, 0 )`.

## Actual behaviour

The mask of the first byte (`%cst`) selects only element 1:

```console
$ mlir-opt repro.mlir --test-emulate-narrow-int="arith-compute-bitwidth=1 memref-load-bitwidth=8" --cse
# (excerpt of the output)
    %cst = arith.constant dense<[false, true, false, false]> : vector<4xi1>
    %cst_1 = arith.constant dense<[true, false, false, false]> : vector<4xi1>
```

Elements 2 and 3 are lost at run time:

```console
$ mlir-opt exec.mlir --test-emulate-narrow-int="arith-compute-bitwidth=1 memref-load-bitwidth=8 disable-atomic-rmw=true" --convert-vector-to-scf --convert-scf-to-cf --convert-vector-to-llvm --finalize-memref-to-llvm --convert-arith-to-llvm --convert-cf-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts | mlir-runner -e main --entry-point-result=void --shared-libs=lib/libmlir_runner_utils.so,lib/libmlir_c_runner_utils.so
( 0, 1, 0, 0 )
( 1, 0, 0, 0 )
```

The same program storing at element 2 instead of 1 prints the right values, `( 0, 0, 1, 2 )` and `( 3, 1, 0, 0 )`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ConvertVectorStore narrow type`, `emulate narrow type vector.store`, `VectorEmulateNarrowType partial store mask`, `narrow type emulation incorrect result` on 2026-12-22; no report of this bug found.
- #131528 (closed) reported wrong code for this same input; PR #189235 fixed the offset, and the store now goes through the partial-store path, which has this second bug. The test added there checks that two stores are emitted, but not their masks.

## AI Declaration

This testcase was generated by an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The number of `true` bits is the number of padding elements in front, not the number of elements to store:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/Vector/Transforms/VectorEmulateNarrowType.cpp#L765-L774

Both numbers are the same when the padding is half a byte, which is what most tests use. With more padding than stored elements (offset 3 for `i2`), `std::fill_n` writes past the end of `frontMaskValues`; from reading the code this stays inside the inline storage of the `SmallVector` for 8-bit containers.

**Possible fix direction (hypothesis):**

Use `frontSubWidthStoreElem` as the count.

</details>
