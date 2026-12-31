# [fuzzer-found][mlir][vector] Canonicalization of a masked one-element vector.reduction without an accumulator drops the mask (wrong result)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`reduce.mlir`:
```mlir
func.func @masked_reduce_one_element_vector_extract(%a : vector<1xf32>, %mask : vector<1xi1>) -> f32 {
  %s = vector.mask %mask { vector.reduction <add>, %a : vector<1xf32> into f32 }
         : vector<1xi1> -> f32
  return %s : f32
}
func.func @main() {
  %a = arith.constant dense<5.0> : vector<1xf32>
  %c0 = arith.constant 0 : index
  %false = arith.constant false
  %buffer = memref.alloc() : memref<1xi1>
  memref.store %false, %buffer[%c0] : memref<1xi1>
  %mask = vector.load %buffer[%c0] : memref<1xi1>, vector<1xi1>
  %r = call @masked_reduce_one_element_vector_extract(%a, %mask) : (vector<1xf32>, vector<1xi1>) -> f32
  vector.print %r : f32
  memref.dealloc %buffer : memref<1xi1>
  return
}
```

Command:
```console
$ mlir-opt reduce.mlir --canonicalize
```

The first function is `@masked_reduce_one_element_vector_extract` of `mlir/test/Dialect/Vector/canonicalize.mlir`, unchanged. To run the program, with `--canonicalize` and without it:

```console
$ mlir-opt reduce.mlir --canonicalize --expand-strided-metadata --convert-vector-to-llvm --finalize-memref-to-llvm --convert-arith-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts | mlir-runner -e main -entry-point-result=void -shared-libs=$LLVM_BUILD/lib/libmlir_runner_utils.so,$LLVM_BUILD/lib/libmlir_c_runner_utils.so
```

I ran the commands on the commit above.

## Expected behaviour

The only element is masked off, so it must not be in the sum. Without `--canonicalize` the program prints `0`: `--convert-vector-to-llvm` lowers the op to `llvm.intr.vp.reduce.fadd` with the start value 0.0, and the LLVM LangRef says that this intrinsic returns the start value if no lane is enabled.

## Actual behaviour

With `--canonicalize` it prints `5`. The mask is gone from the function:

```mlir
  func.func @masked_reduce_one_element_vector_extract(%arg0: vector<1xf32>, %arg1: vector<1xi1>) -> f32 {
    %0 = vector.extract %arg0[0] : f32 from vector<1xf32>
    return %0 : f32
  }
```

The same reduction with an accumulator is right (`@masked_reduce_one_element_vector_addf`, `canonicalize.mlir:3517`): the pattern adds an `arith.select` on the mask bit.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ElideSingleElementReduction`, `vector.mask vector.reduction single element`, `vector.reduction mask canonicalize miscompile`, `vector.mask reduction canonicalize mask dropped`, `masked vector.reduction single element mask false`, `vector.mask canonicalize miscompile` on 2026-12-25; no report of this bug found.
- #241465 (open, PR #256497) is about another pattern: `ChainedReduction` puts a second operation into the `vector.mask`.
- #252053 (open) is about another pass: `--cse` replaces a masked reduction by an equal one outside of the mask.
- The masks were added to this pattern in 51f235c44457 (D144414), together with the test.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`ElideSingleElementReduction` extracts the mask bit, but uses it only if there is an accumulator. Without one, the extracted element replaces the whole `vector.mask`:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/IR/VectorOps.cpp#L865-L876

For an addition without an accumulator, the lowering to LLVM passes 0.0 as the start value:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/VectorToLLVM/ConvertVectorToLLVM.cpp#L821-L832

**Possible fix direction:**

Return failure if there is a mask and no accumulator, or select between the element and the neutral value of the kind. I have not tried either. The CHECK line of `@masked_reduce_one_element_vector_extract` has to change with it.

</details>
