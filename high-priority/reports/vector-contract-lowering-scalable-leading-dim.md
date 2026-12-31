> Draft, not filed. F418.
> High because `convert-vector-to-llvm` gives a wrong result that was shown by execution (with SVE vectors of 256 bits, on QEMU), and because the Linalg vectorizer with upstream's own patterns writes the input. The vectorizer was called from a transform script; no complete pipeline was run.
> A comment on PR #225267 (2026-09-24) names the two helper functions, and one of 2026-09-29 leaves them alone. Look at that discussion again before filing.

# [fuzzer-found][mlir][vector] Lowering vector.contract handles only the first rows of a scalable leading dimension (wrong result)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`weighted.mlir`, the sum of `a(i, j) * w(i)`:
```mlir
func.func @weighted_sum(%a: vector<2x[4]xf32>, %w: vector<2xf32>, %acc: f32) -> f32 {
  %b = vector.broadcast %w : vector<2xf32> to vector<[4]x2xf32>
  %0 = vector.contract {indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (j, i)>, affine_map<(i, j) -> ()>],
                        iterator_types = ["reduction", "reduction"], kind = #vector.kind<add>}
    %a, %b, %acc : vector<2x[4]xf32>, vector<[4]x2xf32> into f32
  return %0 : f32
}
```

Command:
```console
$ mlir-opt weighted.mlir --convert-vector-to-llvm
```

I ran the command on the commit above. `@full_contract2` of `mlir/test/Dialect/Vector/vector-contract-to-dot-transforms.mlir` shows the same if its size 3 is replaced with `[4]`.

## Expected behaviour

Each column of `%b` has `4 * vscale` elements, and all of them take part in the sum. Or the pattern does not match, as `ContractionOpToDotLowering` does since PR #224793 when it would lose rows.

## Actual behaviour

Only the lanes 0 to 3 are written into a zero vector. With `vscale` 2, the lanes 4 to 7 are multiplied by 0. This is the first of the two reductions; the second is the same:

```mlir
    %cst = arith.constant dense<0.000000e+00> : vector<[4]xf32>
    %1 = llvm.extractvalue %0[0] : !llvm.array<2 x vector<[4]xf32>> 
    ...
    %5 = llvm.insertelement %3, %cst[%4 : i64] : vector<[4]xf32>
    ...
    %9 = llvm.insertelement %7, %5[%8 : i64] : vector<[4]xf32>
    ...
    %13 = llvm.insertelement %11, %9[%12 : i64] : vector<[4]xf32>
    ...
    %17 = llvm.insertelement %15, %13[%16 : i64] : vector<[4]xf32>
    %18 = arith.mulf %1, %17 : vector<[4]xf32>
    %19 = llvm.intr.vector.reduce.fadd(%arg2, %18) : (f32, vector<[4]xf32>) -> f32
```

(`...` stands for the constants and the extracts.)

The Linalg vectorizer writes such a contraction. `linalg.mlir` applies it with a scalable reduction dimension, and then the pattern sets that step 4 of `mlir/test/Integration/Dialect/Linalg/CPU/ArmSME/matmul.mlir` uses:

<details>
<summary>linalg.mlir</summary>

```mlir
func.func @weighted_sum(%a: memref<?x?xf32>, %w: memref<?xf32>, %acc: memref<f32>) {
  linalg.generic {indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i)>, affine_map<(i, j) -> ()>], iterator_types = ["reduction", "reduction"]}
    ins(%a, %w : memref<?x?xf32>, memref<?xf32>) outs(%acc : memref<f32>) {
  ^bb0(%x: f32, %y: f32, %s: f32):
    %m = arith.mulf %x, %y : f32
    %r = arith.addf %s, %m : f32
    linalg.yield %r : f32
  }
  return
}
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %op = transform.structured.match ops{["linalg.generic"]} in %root : (!transform.any_op) -> !transform.any_op
    transform.structured.vectorize %op vector_sizes [2, [4]] : !transform.any_op
    %f = transform.structured.match ops{["func.func"]} in %root : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %f {
      transform.apply_patterns.vector.reduction_to_contract
      transform.apply_patterns.vector.transfer_permutation_patterns
      transform.apply_patterns.vector.lower_masked_transfers
      transform.apply_patterns.vector.sink_ops
    } : !transform.any_op
    transform.yield
  }
}
```

</details>

`mlir-opt linalg.mlir --transform-interpreter --test-transform-dialect-erase-schedule --canonicalize` prints, among other lines:

```mlir
    %5 = vector.broadcast %4 : vector<2xf32> to vector<[4]x2xf32>
    %8 = vector.mask %1 { vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types = ["reduction", "reduction"], kind = #vector.kind<add>} %2, %5, %7 : vector<2x[4]xf32>, vector<[4]x2xf32> into f32 } : vector<2x[4]xi1> -> f32
```

I compiled the program for AArch64 with SVE and ran it on two rows of ones, one vector wide, with the weights 1 and 1:

| SVE vector length | vectorized | `--convert-linalg-to-loops` |
|---|---:|---:|
| 128 bits, 4 lanes | 8 | 8 |
| 256 bits, 8 lanes | **8** | 16 |

<details>
<summary>How it was run</summary>

`call.c`:
```c
int printf(const char *, ...);
void weighted_sum(float *, float *, long, long, long, long, long, float *, float *, long, long, long, float *, float *, long);
int main(void) {
  static float a[16]; float w[2] = {1, 1}, s = 0; long lanes;
  __asm__("cntw %0" : "=r"(lanes));
  for (int i = 0; i < 2 * lanes; ++i) a[i] = 1;
  weighted_sum(a, a, 0, 2, lanes, lanes, 1, w, w, 0, 2, 1, &s, &s, 0);
  printf("%ld lanes: 2 rows of %ld ones, weights 1 and 1: %g, should be %ld\n", lanes, lanes, (double)s, 2 * lanes);
  return 0;
}
```

```console
$ mlir-opt linalg.mlir --transform-interpreter --test-transform-dialect-erase-schedule --convert-vector-to-scf --arm-sve-legalize-vector-storage --convert-vector-to-llvm=enable-arm-sve --test-lower-to-llvm -o vectorized.mlir
$ mlir-translate --mlir-to-llvmir vectorized.mlir -o vectorized.ll
$ clang --target=aarch64-linux-gnu -march=armv8-a+sve -O2 -static -fuse-ld=lld -Wno-override-module vectorized.ll call.c -o vectorized
$ qemu-aarch64 -cpu max,sve-max-vq=2 ./vectorized
8 lanes: 2 rows of 8 ones, weights 1 and 1: 8, should be 16
```

For the last column the first command is `mlir-opt linalg.mlir --test-transform-dialect-erase-schedule --convert-linalg-to-loops --test-lower-to-llvm`.

`clang` came from another build of LLVM (24.0.0git), because my build of the commit above has no AArch64 target.

</details>

A plain matrix multiplication is affected, too, if the lowering is not the default one. This is `@contract_to_dot_matmat` of the same test file with `[4]` as the size of the dimension that is summed. It is right with `--convert-vector-to-llvm`, and loses the lanes with `--convert-vector-to-llvm=vector-contract-lowering=outerproduct`, `=parallelarith` and `=llvmintr`:

```mlir
#matmat_accesses = [
  affine_map<(i, j, k) -> (i, k)>,
  affine_map<(i, j, k) -> (k, j)>,
  affine_map<(i, j, k) -> (i, j)>
]
#matmat_trait = {
  indexing_maps = #matmat_accesses,
  iterator_types = ["parallel", "parallel", "reduction"]
}
func.func @contract_to_dot_matmat(%lhs: vector<2x[4]xf32>,
                        %rhs: vector<[4]x2xf32>,
                        %init: vector<2x2xf32>) -> vector<2x2xf32> {
  %res = vector.contract #matmat_trait %lhs, %rhs, %init
    : vector<2x[4]xf32>, vector<[4]x2xf32> into vector<2x2xf32>
  return %res : vector<2x2xf32>
}
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `reshapeLoad scalable`, `ContractionOpLowering scalable`, `"vector.contract" scalable lowerReduction`, `vector.contract scalable reduction dimension convert-vector-to-llvm`, `LowerVectorContract scalable`, `vector-contract-lowering=dot scalable`, `mlir scalable vector.contract wrong result lanes vscale` on 2026-12-28; no issue and no patch for this bug found.
- The discussion of PR #225267 mentions this code: a comment of 2026-09-24 says that `reshapeLoad` and `reshapeStore` lack the check for scalable dimensions, and one of 2026-09-29 leaves them alone for now. The PR itself (merged) changes the warp distribution only.
- PR #224793 (merged) fixed the same kind of omission in `ContractionOpToDotLowering`, for scalable dimensions of the result. It does not change `reshapeLoad`.
- #250128 is about the unroll patterns in `VectorUnroll.cpp`, which give invalid IR for some scalable vectors.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`reshapeLoad` takes one position of a dimension that is not the leading one. It goes over the leading dimensions with `getDimSize(0)`, which is the minimum size if the dimension is scalable, and inserts into a zero vector:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/LowerVectorContract.cpp#L94-L107

`lowerReduction` calls it without a check:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Vector/Transforms/LowerVectorContract.cpp#L1149-L1151

`lowerParallel` rejects a scalable dimension only if it is the one that is unrolled. `reshapeStore` has the same loop.

**Possible fix direction (not tried):**

Fail to match if a dimension in front of the unrolled one is scalable. The two helpers return a plain `Value`, so either they return `FailureOr<Value>` or their callers check first. Or transpose the operand first, so that the unrolled dimension becomes the leading one.

</details>
