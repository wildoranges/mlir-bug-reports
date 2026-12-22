> Draft, not filed. I do not plan to file it unless someone asks.

# [fuzzer-found][mlir][affine] affine.parallel verifier sums the bound group sizes in `unsigned` and accepts negative or wrapping sizes; the printer and --lower-affine then assert

## LLVM version and environment

- Commit: `f4f536f5fc51d874a6815f5817f2976296295aaa` (2026-12-20)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

**About the input:** the custom syntax cannot express it, because it computes `lowerBoundsGroups`/`upperBoundsGroups`
from the number of entries in each `max(...)`/`min(...)`; it has to be written in generic form. The op is a 2-D
loop whose `lowerBoundsGroups` is `[-1, 2]`, with a lower-bound map that has one result.

`repro.mlir`:
```mlir
"func.func"() <{function_type = (memref<4x4xf32>) -> (), sym_name = "p"}> ({
^bb0(%m: memref<4x4xf32>):
  %cst = "arith.constant"() <{value = 1.000000e+00 : f32}> : () -> f32
  "affine.parallel"() <{lowerBoundsGroups = dense<[-1, 2]> : tensor<2xi32>, lowerBoundsMap = affine_map<() -> (0)>, reductions = [], steps = [1, 1], upperBoundsGroups = dense<1> : tensor<2xi32>, upperBoundsMap = affine_map<() -> (4, 4)>}> ({
  ^bb0(%i: index, %j: index):
    "memref.store"(%cst, %m, %i, %j) : (f32, memref<4x4xf32>, index, index) -> ()
    "affine.yield"() : () -> ()
  }) : () -> ()
  "func.return"() : () -> ()
}) : () -> ()
```

`repro2.mlir` has no negative group size: `[2147483647, 2147483647, 5]` for a 3-D loop whose lower-bound map has three
results (the sum 4294967299 is 3 modulo 2^32):
```mlir
"builtin.module"() ({
  "func.func"() <{function_type = (memref<4x4x4xf32>) -> (), sym_name = "p"}> ({
  ^bb0(%arg0: memref<4x4x4xf32>):
    %0 = "arith.constant"() <{value = 1.000000e+00 : f32}> : () -> f32
    "affine.parallel"() <{lowerBoundsGroups = dense<[2147483647, 2147483647, 5]> : tensor<3xi32>, lowerBoundsMap = affine_map<() -> (0, 0, 0)>, reductions = [], steps = [1, 1, 1], upperBoundsGroups = dense<1> : tensor<3xi32>, upperBoundsMap = affine_map<() -> (4, 4, 4)>}> ({
    ^bb0(%arg1: index, %arg2: index, %arg3: index):
      "memref.store"(%0, %arg0, %arg1, %arg2, %arg3) : (f32, memref<4x4x4xf32>, index, index, index) -> ()
      "affine.yield"() : () -> ()
    }) : () -> ()
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()
```

Commands:
```console
$ mlir-opt repro.mlir --mlir-print-op-generic -o /dev/null && echo verifies
$ mlir-opt repro.mlir
$ mlir-opt repro.mlir --lower-affine --mlir-print-op-generic
$ mlir-opt repro2.mlir --mlir-print-op-generic -o /dev/null && echo verifies
$ mlir-opt repro2.mlir
$ mlir-opt repro2.mlir --lower-affine --mlir-print-op-generic
```

I ran these commands on the commit above.

## Expected behaviour

The verifier should reject both ops: a group size must be positive, and the groups must add up to the number of map
results. With groups `[3, 2]` for the same one-result map it does:

```console
$ mlir-opt control.mlir --mlir-print-op-generic
control.mlir:4:3: error: 'affine.parallel' op expected lower bounds map to have 5 results
```

## Actual behaviour

Both inputs verify; printing them in the custom format, or lowering them with `--lower-affine`, aborts:

```console
$ mlir-opt repro.mlir --mlir-print-op-generic -o /dev/null && echo verifies
verifies
$ mlir-opt repro.mlir
mlir-opt: .../llvm/include/llvm/ADT/ArrayRef.h:186: ArrayRef<T> llvm::ArrayRef<mlir::AffineExpr>::slice(size_t, size_t) const [T = mlir::AffineExpr]: Assertion `N + M <= size() && "Invalid specifier"' failed.
...
#12 ... printMinMaxBound(mlir::OpAsmPrinter&, mlir::AffineMapAttr, mlir::DenseIntElementsAttr, mlir::ValueRange, llvm::StringRef) AffineOps.cpp:4421:32
...
#14 ... mlir::affine::AffineParallelOp::print(mlir::OpAsmPrinter&) AffineOps.cpp:4432:5
$ mlir-opt repro.mlir --lower-affine --mlir-print-op-generic
mlir-opt: .../llvm/include/llvm/ADT/ArrayRef.h:186: ArrayRef<T> llvm::ArrayRef<mlir::AffineExpr>::slice(size_t, size_t) const [T = mlir::AffineExpr]: Assertion `N + M <= size() && "Invalid specifier"' failed.
...
#12 ... mlir::affine::AffineParallelOp::getLowerBoundMap(unsigned int) AffineOps.cpp:4185:1
#13 ... (anonymous namespace)::AffineParallelLowering::matchAndRewrite(mlir::affine::AffineParallelOp, mlir::PatternRewriter&) const AffineToStandard.cpp:184:57
...
#32 ... (anonymous namespace)::LowerAffine::runOnOperation() AffineToStandard.cpp:570:16
$ mlir-opt repro2.mlir --mlir-print-op-generic -o /dev/null && echo verifies
verifies
$ mlir-opt repro2.mlir
mlir-opt: .../llvm/include/llvm/ADT/ArrayRef.h:186: ArrayRef<T> llvm::ArrayRef<mlir::AffineExpr>::slice(size_t, size_t) const [T = mlir::AffineExpr]: Assertion `N + M <= size() && "Invalid specifier"' failed.
...
#12 ... printMinMaxBound(mlir::OpAsmPrinter&, mlir::AffineMapAttr, mlir::DenseIntElementsAttr, mlir::ValueRange, llvm::StringRef) AffineOps.cpp:4421:32
...
#14 ... mlir::affine::AffineParallelOp::print(mlir::OpAsmPrinter&) AffineOps.cpp:4432:5
$ mlir-opt repro2.mlir --lower-affine --mlir-print-op-generic
mlir-opt: .../llvm/include/llvm/ADT/ArrayRef.h:186: ArrayRef<T> llvm::ArrayRef<mlir::AffineExpr>::slice(size_t, size_t) const [T = mlir::AffineExpr]: Assertion `N + M <= size() && "Invalid specifier"' failed.
...
#12 ... mlir::affine::AffineParallelOp::getLowerBoundMap(unsigned int) AffineOps.cpp:4185:1
#13 ... (anonymous namespace)::AffineParallelLowering::matchAndRewrite(mlir::affine::AffineParallelOp, mlir::PatternRewriter&) const AffineToStandard.cpp:184:57
```

The same happens with the upper-bound groups (`getUpperBoundMap`, `AffineToStandard.cpp:190`). `--canonicalize` leaves
both ops unchanged.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: Searched open and closed `llvm/llvm-project` issues and PRs for `lowerBoundsGroups`, `affine.parallel lowerBoundsGroups`, `affine.parallel upperBoundsGroups`, `AffineParallelOp verify`, `affine.parallel getSliceMap`, `getSliceMap`, `printMinMaxBound`, `"Invalid specifier" affine`, `affine.parallel crash` and `affine.parallel verifier` on 2026-12-20; no duplicate found.
- Related, other causes: #120186 / PR #127611 (the verifier now rejects groups of size 0), #59929 (closed, empty `min`/`max` chain) and #237734 (open, `--lower-affine` on `mod`/`floordiv` bounds).

## AI Declaration

This testcase was generated by an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`AffineParallelOp::verify` reads each group size with `getZExtValue()` into an `unsigned`, rejects only 0, and adds
the sizes in `unsigned` before comparing the sum with the number of map results:

https://github.com/llvm/llvm-project/blob/f4f536f5fc51d874a6815f5817f2976296295aaa/mlir/lib/Dialect/Affine/IR/AffineOps.cpp#L4312-L4333

The group attribute holds `i32` values, so `-1` is read as 4294967295, and 4294967295 + 2 is 1 modulo 2^32: the sum
matches the one-result map. Neither the size of a single group nor the overflow of the sum is checked.

Code that slices the bound map by group then uses the individual group size, and `AffineMap::getSliceMap` asserts in
`ArrayRef::slice`: the printer, and `getLowerBoundMap`/`getUpperBoundMap`, which `AffineParallelLowering` calls:

https://github.com/llvm/llvm-project/blob/f4f536f5fc51d874a6815f5817f2976296295aaa/mlir/lib/Dialect/Affine/IR/AffineOps.cpp#L4409-L4425

https://github.com/llvm/llvm-project/blob/f4f536f5fc51d874a6815f5817f2976296295aaa/mlir/lib/Dialect/Affine/IR/AffineOps.cpp#L4179-L4193

**Possible fix direction (hypothesis):**

Check each group size in the verifier: it must be positive and at most the number of map results not yet assigned to
a group. That also keeps the running sum from overflowing.

</details>
