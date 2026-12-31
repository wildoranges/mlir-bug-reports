# [fuzzer-found][mlir][vector] Canonicalization of vector.reduction takes a scalable vector<[1]xf32> for a vector of one element (wrong result)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`sum.mlir`:
```mlir
func.func @reduce_scalable_f32(%arg0: vector<[1]xf32>) -> f32 {
  %0 = vector.reduction <add>, %arg0 : vector<[1]xf32> into f32
  return %0 : f32
}
func.func @sum(%buffer: memref<?xf32>) -> f32 {
  %c0 = arith.constant 0 : index
  %v = vector.load %buffer[%c0] : memref<?xf32>, vector<[1]xf32>
  %0 = call @reduce_scalable_f32(%v) : (vector<[1]xf32>) -> f32
  return %0 : f32
}
```

Command:
```console
$ mlir-opt sum.mlir --canonicalize
```

The first function is `@reduce_scalable_f32` of `mlir/test/Dialect/Vector/break-down-vector-reduction.mlir`, unchanged. I ran the command on the commit above.

`main.c`, to run the program:
```c
#include <stdio.h>
float sum(float *allocated, float *aligned, long offset, long size, long stride);
int main(void) {
  float a[16];
  for (int i = 0; i < 16; i++) a[i] = i + 1;
  printf("%g\n", sum(a, a, 0, 16, 1));
  return 0;
}
```

```console
$ mlir-opt sum.mlir --canonicalize --convert-vector-to-llvm --finalize-memref-to-llvm --convert-arith-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts | mlir-translate --mlir-to-llvmir | llc -mtriple=aarch64-linux-gnu -mattr=+sve -filetype=obj -o sum.o
$ clang --target=aarch64-linux-gnu -static main.c sum.o -o sum
$ qemu-aarch64 -cpu max,sve-max-vq=4 ./sum
```

`llc` came from another build of LLVM (43574226b712), because my build of the commit above has no AArch64 target.

## Expected behaviour

A `vector<[1]xf32>` has `vscale` elements. With SVE vectors of 512 bits `vscale` is 4, so the sum is 1 + 2 + 3 + 4. Without `--canonicalize` the program prints `10`.

## Actual behaviour

With `--canonicalize` it prints `1`. Only the first element is left:

```mlir
  func.func @reduce_scalable_f32(%arg0: vector<[1]xf32>) -> f32 {
    %0 = vector.extract %arg0[0] : f32 from vector<[1]xf32>
    return %0 : f32
  }
```

With 256 bits (`sve-max-vq=2`) it prints `1` instead of `3`. With 128 bits `vscale` is 1 and both are right.

The sparse vectorizer writes such an op. For `@sum_reduction_f32` of `mlir/test/Integration/Dialect/SparseTensor/CPU/sparse_reductions.mlir`,

```console
$ mlir-opt sparse-sum.mlir --pass-pipeline='builtin.module(sparse-reinterpret-map,sparsification,cse,sparse-vectorization{vl=1 enable-vla-vectorization=true})'
```

prints `vector.reduction <add>, %7 : vector<[1]xf32> into f32`. With `--sparsifier="enable-arm-sve=true vl=1"` the output has an `llvm.extractelement` of the first element in its place; with `vl=2` it has an `llvm.intr.vector.reduce.fadd`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ElideSingleElementReduction`, `vector.reduction scalable single element`, `vector.reduction scalable canonicalize`, `"vector.reduction" vscale miscompile`, `vector.reduction vector<[1]xf32>` on 2026-12-25; no report of this bug found.
- #256565 is another omission of the same pattern: it drops the mask of a masked one-element reduction without an accumulator.
- The same kind of omission was fixed in PR #225267 (warp distribution rejects scalable reductions) and PR #224174 (unrolling of `vector.multi_reduction` rejects a scalable outer dimension).

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`ElideSingleElementReduction` checks only `getDimSize(0)`, which is the minimum size of a scalable dimension:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/IR/VectorOps.cpp#L861-L868

`BreakDownVectorReduction` checks `isScalable()` first, and the test that the function comes from says "Scalable vectors are not supported":

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/VectorTransforms.cpp#L2373-L2375

**Possible fix direction:**

Return failure if the source vector is scalable. I have not tried it.

</details>
