> **Draft note (delete before filing).** Draft, not filed. F427, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 3: `convert-vector-to-llvm` gives a wrong result, shown by execution; and an upstream pass (`sparse-vectorization`) writes the input. Against it: the length `[1]` is unusual. `sparse-vectorization` writes it only with `vl=1` and scalable vectors, two options that are off by default, and IREE avoids it on purpose. The whole output of `--sparsifier` was read as LLVM IR, not executed.
> [F392](one-element-reduction-scalable-vector.md) (#256568) is the same kind of bug in the canonicalization of `vector.reduction`.

# [fuzzer-found][mlir][llvm] The fold of llvm.shufflevector drops the splat of a scalable vector<[1]xf32> (convert-vector-to-llvm lowers vector.broadcast wrongly)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`broadcast.mlir`:
```mlir
func.func @broadcast_vec1d_from_f32_scalable(%arg0: f32) -> vector<[1]xf32> {
  %0 = vector.broadcast %arg0 : f32 to vector<[1]xf32>
  return %0 : vector<[1]xf32>
}
```

Command:
```console
$ mlir-opt broadcast.mlir --convert-vector-to-llvm
```

This is `@broadcast_vec1d_from_f32_scalable` of `mlir/test/Conversion/VectorToLLVM/vector-to-llvm.mlir`. I only changed the length from `[2]` to `[1]`.

`fold.mlir` shows the fold itself, with `--canonicalize`. It is `@fold_shufflevector` of `mlir/test/Dialect/LLVMIR/canonicalize.mlir` with `vector<[1]xf32>` in place of `vector<1xf32>`:
```mlir
llvm.func @fold_shufflevector(%v1 : vector<[1]xf32>, %v2 : vector<[1]xf32>) -> vector<[1]xf32> {
  %c = llvm.shufflevector %v1, %v2 [0] : vector<[1]xf32>
  llvm.return %c : vector<[1]xf32>
}
```

I ran the commands on the commit above.

## Expected behaviour

A `vector<[1]xf32>` has `vscale` elements, and all of them get the value. With `vector<[2]xf32>` the lowering keeps the splat: `llvm.shufflevector %2, %0 [0, 0] : vector<[2]xf32>`.

For scalable vectors the LLVM LangRef and the verifier of `llvm.shufflevector` allow only a mask of zeros (and `undef` or `poison` in LLVM), which spreads the first element over the whole vector.

## Actual behaviour

The splat is missing. Only the first element has the value, the others are poison:

```mlir
    %0 = llvm.mlir.poison : vector<[1]xf32>
    %1 = llvm.mlir.constant(0 : i32) : i32
    %2 = llvm.insertelement %arg0, %0[%1 : i32] : vector<[1]xf32>
    return %2 : vector<[1]xf32>
```

`mlir-opt fold.mlir --canonicalize` replaces the shuffle by `%v1`, so the result is all elements of `%v1` and not the first one repeated.

**How such input arises.** `sparse-vectorization` writes the broadcast for `@scale_d` of `mlir/test/Dialect/SparseTensor/sparse_vector.mlir` (`x(i) = a(i) * b`), when the vector length is 1 and scalable. After `--sparsifier="vl=1 enable-arm-sve=true enable-runtime-library=false"` and `mlir-translate --mlir-to-llvmir` both the factor and the bound of the loop mask are in the first element only:

```llvm
%64 = insertelement <vscale x 1 x i32> poison, i32 %63, i32 0
%65 = icmp slt <vscale x 1 x i32> %61, %64
...
%69 = insertelement <vscale x 1 x float> poison, float %6, i32 0
%70 = fmul <vscale x 1 x float> %68, %69
```

With `vl=2` there is a `shufflevector` in front of the `fmul`.

**Execution.** `scale.mlir` multiplies the elements of one vector by a broadcast value:
```mlir
func.func @broadcast_vec1d_from_f32_scalable(%arg0: f32) -> vector<[1]xf32> {
  %0 = vector.broadcast %arg0 : f32 to vector<[1]xf32>
  return %0 : vector<[1]xf32>
}
func.func @splat(%from: !llvm.ptr, %to: !llvm.ptr, %x: f32) {
  %b = call @broadcast_vec1d_from_f32_scalable(%x) : (f32) -> vector<[1]xf32>
  %v = llvm.load %from : !llvm.ptr -> vector<[1]xf32>
  %p = arith.mulf %v, %b : vector<[1]xf32>
  llvm.store %p, %to : vector<[1]xf32>, !llvm.ptr
  return
}
```

`main.c`:
```c
#include <stdio.h>
void splat(const float *from, float *to, float x);
int main(void) {
  float a[16], b[16] = {0};
  for (int i = 0; i < 16; i++) a[i] = i + 1;
  splat(a, b, 7.0f);
  printf("%g %g %g %g\n", b[0], b[1], b[2], b[3]);
  return 0;
}
```

```console
$ mlir-opt scale.mlir --convert-vector-to-llvm --convert-arith-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts | mlir-translate --mlir-to-llvmir | llc -mtriple=aarch64-linux-gnu -mattr=+sve -filetype=obj -o scale.o
$ clang --target=aarch64-linux-gnu -static main.c scale.o -o scale
$ qemu-aarch64 -cpu max,sve-max-vq=4 ./scale
7 0 0 0
```

With SVE vectors of 512 bits `vscale` is 4, so it should print `7 14 21 28`. The same program with `vector<[2]xf32>` prints that. `llc` came from another build of LLVM (24.0.0git), because my build of the commit above has no AArch64 target.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ShuffleVectorOp fold`, `llvm.shufflevector scalable fold`, `mlir LLVM dialect shufflevector single element fold`, `"llvm.shufflevector" scalable`, `vector.broadcast scalable convert-vector-to-llvm`, `vector<[1]xf32> broadcast` on 2026-12-28; no report of this bug found.
- PR #162946 added the fold, for vectors with a single element. It does not mention scalable vectors.
- #256568 is the same kind of bug in the canonicalization of `vector.reduction`; #251394 (closed) was one in the fold of `vector.transpose` of a broadcast.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The fold asks for `getNumElements() != 1`. For a scalable vector that is the minimum number of elements:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/LLVMIR/IR/LLVMVectorOps.cpp#L61-L80

The lowering of `vector.broadcast` creates the shuffle with `createOrFold`, so it is gone at once:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/VectorToLLVM/ConvertVectorToLLVM.cpp#L1886-L1899

**Possible fix direction (not tried):**

Return no result from the fold when the vector is scalable.

</details>
