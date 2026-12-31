> **Draft note (delete before filing).** Draft, not filed. F384, mid priority. Not filed. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `convert-xegpu-to-xevm` asserts on valid IR, on its own and in `gpu-lower-to-xevm-pipeline` with `xegpu-op-level=lane` (the default workgroup level stops earlier, in the layout propagation), but nothing was found that writes a `vector.bitcast` of an `arith.trunci` to a float vector.
> PR #249656 (open) changes the same function for another bug (#249202). From reading it, the first reproducer here still asserts with it, the second one does not.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][vector] The rewrite of vector.bitcast(arith.trunci) creates an arith.trunci or arith.extui with a float result when the bitcast result is a float vector (assertion failure in convert-xegpu-to-xevm)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`low_halves.mlir`:
```mlir
func.func @low_halves(%a: vector<8xi32>) -> vector<8xf16> {
  %0 = arith.trunci %a : vector<8xi32> to vector<8xi16>
  %1 = vector.bitcast %0 : vector<8xi16> to vector<8xf16>
  return %1 : vector<8xf16>
}
```

Command:
```console
$ mlir-opt low_halves.mlir --pass-pipeline="builtin.module(func.func(convert-xegpu-to-xevm))"
```

The function takes the low 16 bits of each `i32` and reads them as `f16`. I ran the command on the commit above.

`f3.mlir` is `@f3` of `mlir/test/Dialect/Vector/vector-rewrite-narrow-types.mlir`. I only changed the result type from `vector<2xi32>` to `vector<2xf32>`:
```mlir
func.func @f3(%a: vector<16xi16>) -> vector<2xf32> {
  %0 = arith.trunci %a : vector<16xi16> to vector<16xi4>
  %1 = vector.bitcast %0 : vector<16xi4> to vector<2xf32>
  return %1 : vector<2xf32>
}
```

```console
$ mlir-opt f3.mlir --pass-pipeline="builtin.module(func.func(convert-xegpu-to-xevm))"
```

## Expected behaviour

The pattern gives a value of the type `vector<8xf16>`, or it does not match. With a result of `vector<16xi8>` in `low_halves.mlir` the pass succeeds, and the output is right.

## Actual behaviour

```
Casting.h:567: decltype(auto) llvm::cast(From &) [To = mlir::IntegerType, From = mlir::Type]: Assertion `isa<To>(Val) && "cast<Ty>() argument of incompatible type!"' failed.
```

The stack has `arith::TruncIOp::fold` for `low_halves.mlir` and `arith::ExtUIOp::fold` for `f3.mlir`.

The same function in a `gpu.module` makes the upstream pipeline assert at the lane level:

```console
$ mlir-opt pipeline.mlir --gpu-lower-to-xevm-pipeline="xegpu-op-level=lane binary-format=skip"
```

`pipeline.mlir`:
```mlir
gpu.module @test {
  gpu.func @low_halves(%a: vector<8xi32>) -> vector<8xf16> {
    %0 = arith.trunci %a : vector<8xi32> to vector<8xi16>
    %1 = vector.bitcast %0 : vector<8xi16> to vector<8xf16>
    gpu.return %1 : vector<8xf16>
  }
}
```

IREE uses the same patterns in `iree-codegen-emulate-narrow-type`. That pass asserts in the same way on the first two files (IREE `d7527a5cff72`).

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `RewriteBitCastOfTruncI`, `vector.bitcast arith.trunci f32 crash`, `populateVectorNarrowTypeRewritePatterns`, `vector.bitcast trunci float result`, `vector-rewrite-narrow-types crash`, `arith.trunci f32 invalid bitcast rewrite` on 2026-12-25; no report of this bug found.
- #249202 is another bug in the same pattern: wrong values when the result element is wider than the input of the `trunci`. Its fix, PR #249656 (open), makes the pattern skip `f3.mlir`. From reading it, `low_halves.mlir` still gets an `arith.trunci` with the float type.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`RewriteBitCastOfTruncI` rebuilds the bits with shuffles, shifts and ors of integers. Then it creates an `arith.trunci` or `arith.extui` with the result type of the `vector.bitcast`:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/VectorEmulateNarrowType.cpp#L2072-L2089

The precondition checks the scalable flag, the rank, and that the bit width is a multiple of 8. It does not check that the element type is an integer:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/VectorEmulateNarrowType.cpp#L1617-L1642

The greedy driver then folds the new op, and the folder casts the element type to `IntegerType`.

**Possible fix direction (not tried):**

Do not match if the result element type is not a signless integer. Or create the integer vector with the same bit width and cast it with `arith.bitcast`.

</details>
