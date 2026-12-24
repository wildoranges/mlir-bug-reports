> Draft, not filed. I do not plan to file it unless someone asks. F318.
> Lower because it needs an empty memref and a mask that is all false, and the division by zero is only visible at `-O0`: with `-O1` and higher the optimizer moves the division into the branch. No real program was found. The pass is meant for Intel GPUs; it was run on x86 here.
> The IREE pass `iree-llvmcpu-virtual-vector-lowering` uses the same pattern for memrefs with a strided layout and has the same problem there.

# [fuzzer-found][mlir][vector] The lowering of vector.gather to conditional loads divides by the memref sizes outside of the mask (division by zero for an empty memref whose mask is all false)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`gather.mlir`:
```mlir
func.func @gather_memref_2d_delinearize(
    %base: memref<4x?xf32>,
    %v: vector<4xi32>, %mask: vector<4xi1>,
    %pass_thru: vector<4xf32>) -> vector<4xf32> {
  %c0 = arith.constant 0 : index
  %0 = vector.gather %base[%c0, %c0][%v], %mask, %pass_thru
    : memref<4x?xf32>, vector<4xi32>,
      vector<4xi1>, vector<4xf32> into vector<4xf32>
  return %0 : vector<4xf32>
}
func.func @main() {
  %n = arith.constant 0 : index
  %v = arith.constant dense<[0, 1, 0, 1]> : vector<4xi32>
  %mask = arith.constant dense<false> : vector<4xi1>
  %pass = arith.constant dense<[1.0, 2.0, 3.0, 4.0]> : vector<4xf32>
  %m = memref.alloc(%n) : memref<4x?xf32>
  %r = call @gather_memref_2d_delinearize(%m, %v, %mask, %pass) : (memref<4x?xf32>, vector<4xi32>, vector<4xi1>, vector<4xf32>) -> vector<4xf32>
  vector.print %r : vector<4xf32>
  return
}
```

Command:
```console
$ mlir-opt gather.mlir --xegpu-vector-linearize --convert-vector-to-scf --lower-affine --convert-scf-to-cf --convert-vector-to-llvm --expand-strided-metadata --lower-affine --finalize-memref-to-llvm --convert-math-to-llvm --convert-arith-to-llvm --convert-cf-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts | mlir-runner -O0 -e main -entry-point-result=void -shared-libs=$LLVM_BUILD/lib/libmlir_c_runner_utils.so,$LLVM_BUILD/lib/libmlir_runner_utils.so
```

`static.mlir` is the same gather with a static size of 0:
```mlir
func.func @gather_memref_2d_delinearize(
    %base: memref<4x0xf32>,
    %v: vector<4xi32>, %mask: vector<4xi1>,
    %pass_thru: vector<4xf32>) -> vector<4xf32> {
  %c0 = arith.constant 0 : index
  %0 = vector.gather %base[%c0, %c0][%v], %mask, %pass_thru
    : memref<4x0xf32>, vector<4xi32>,
      vector<4xi1>, vector<4xf32> into vector<4xf32>
  return %0 : vector<4xf32>
}
```

```console
$ mlir-opt static.mlir --xegpu-vector-linearize
```

The gather is `@gather_memref_2d_delinearize` of `mlir/test/Dialect/Vector/vector-gather-lowering.mlir`; I only changed the memref type. I ran the commands on the commit above.

## Expected behaviour

The program prints the pass-through values `( 1, 2, 3, 4 )`, as it does without `--xegpu-vector-linearize`. The description of `vector.gather` says that a result element is taken from the pass-through vector if its mask bit is not set.

## Actual behaviour

The first command ends with SIGFPE. With `-O1`, `-O2` or `-O3` it prints the right values, but the undefined behaviour is still in the IR. The second command fails:

```
static.mlir:6:8: error: 'affine.delinearize_index' op no basis element may be statically non-positive
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `Gather1DToConditionalLoads`, `vector.gather delinearize`, `vector.gather empty memref`, `xegpu-vector-linearize gather` on 2026-12-23; no report of this bug found.
- The delinearization was added in PR #184706.
- PR #250050 (open) replaces it by a flat view for contiguous memrefs and folds statically empty ones. From reading it, memrefs with a strided layout still take the old path.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`Gather1DToConditionalLoads` creates the `affine.delinearize_index` for each element in front of the `scf.if` that checks the mask, so it also runs for elements that are masked off:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/LowerVectorGather.cpp#L266-L317

The description of `affine.delinearize_index` says that a dynamic basis element of 0 causes undefined behaviour. The lowering makes a real division of it.

**Possible fix direction:**

Create the `affine.delinearize_index` inside of the `scf.if`. As a local experiment I did that. The program then prints the right values at `-O0`, also with a strided layout. `static.mlir` still fails and needs a fold to the pass-through vector. `vector-gather-lowering.mlir` and `xegpu-vector-linearize.mlir` expect the current order and have to be updated; otherwise the tests in `Dialect/{Affine,Arith,Func,GPU,Linalg,MemRef,SCF,SparseTensor,SPIRV,Tensor,Tosa,Vector,XeGPU}`, `Conversion` and `Transforms` give the same results as before.

</details>
