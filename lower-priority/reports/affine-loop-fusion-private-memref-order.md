> Draft, not filed. I do not plan to file it unless someone asks. F313.
> Lower because both outputs are valid and mean the same. Only the order of two allocations differs. No pipeline of upstream, IREE, torch-mlir, onnx-mlir or Triton was found that runs the pass.

# [fuzzer-found][mlir][affine] affine-loop-fusion creates private memrefs in the order of a DenseMap with pointer keys (the output changes from run to run)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`fusion.mlir`:
```mlir
func.func @two_private(%v: f32, %w: i32, %out: memref<10xf32>) {
  %a = memref.alloc() : memref<10xf32>
  %b = memref.alloc() : memref<10xi32>
  affine.for %i = 0 to 10 {
    affine.store %v, %a[%i] : memref<10xf32>
    affine.store %w, %b[%i] : memref<10xi32>
  }
  affine.for %i = 0 to 10 {
    %x = affine.load %a[%i] : memref<10xf32>
    %y = affine.load %b[%i] : memref<10xi32>
    %z = arith.sitofp %y : i32 to f32
    %s = arith.addf %x, %z : f32
    affine.store %s, %out[%i] : memref<10xf32>
  }
  return
}
```

Command:
```console
$ for i in $(seq 40); do mlir-opt fusion.mlir --pass-pipeline='builtin.module(func.func(affine-loop-fusion))' | sha256sum; done | sort | uniq -c
```

I ran the command on the commit above.

## Expected behaviour

The same output in every run.

## Actual behaviour

There are two outputs; in my run one came 23 times and the other 17 times. They differ in the order of the two new allocations:

```mlir
    %alloc = memref.alloc() : memref<1xi32>
    %alloc_0 = memref.alloc() : memref<1xf32>
```

```mlir
    %alloc = memref.alloc() : memref<1xf32>
    %alloc_0 = memref.alloc() : memref<1xi32>
```

Without address space randomization (`setarch -R`) there is only one. `loop-fusion.mlir` and `loop-fusion-4.mlir` in `mlir/test/Dialect/Affine` also give two outputs with their own RUN lines.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `affine-loop-fusion nondeterministic`, `affine-loop-fusion non-deterministic`, `LoopFusion DenseMap order`, `privateMemRefToStores` on 2026-12-23; no report of this bug found.
- #225894 (fixed by PR #233438) was the same kind of bug in Flang: a pass iterated over a `DenseMap`, and the fix uses a `MapVector`.

## AI Declaration

I noticed this while I compared the outputs of repeated runs for an automated MLIR testing tool that I am working on. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`privateMemRefToStores` is a `DenseMap` with `Value` keys, and the pass iterates over it to create the allocations:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Affine/Transforms/LoopFusion.cpp#L1107-L1125

The LLVM Coding Standards have a section, "Beware of non-determinism due to ordering of pointers", that asks not to do this.

**Possible fix direction:**

Use a `MapVector`. As a local experiment I did that. The input and the two test files then give one output each, and the tests in `Dialect/{Affine,Arith,Func,GPU,Linalg,MemRef,SCF,SparseTensor,SPIRV,Tensor,Tosa,Vector,XeGPU}`, `Conversion` and `Transforms` give the same results as before.

</details>
