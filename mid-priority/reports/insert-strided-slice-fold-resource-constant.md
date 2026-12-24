> **Draft note (delete before filing).** F293, mid priority. Not filed. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid, like F029: the crash is in `--canonicalize`, on valid IR, but no pipeline was found that gives it a vector constant in resource form. The one pass found that writes such constants, `iree-util-import-resources`, is a tool pass that no IREE pipeline uses (`iree-opt --iree-util-import-resources --canonicalize` asserts on the unmodified upstream test `@insert_strided_1d_constant`). Do not present IREE as affected.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][vector] InsertStridedSliceConstantFolder asserts on dense_resource constants (--canonicalize)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`resource.mlir`:
```mlir
func.func @insert() -> vector<3xi32> {
  %dest = arith.constant dense_resource<blob> : vector<3xi32>
  %src = arith.constant dense<4> : vector<1xi32>
  %0 = vector.insert_strided_slice %src, %dest offsets = [0], strides = [1] : vector<1xi32> into vector<3xi32>
  return %0 : vector<3xi32>
}

{-#
  dialect_resources: {
    builtin: {
      blob: "0x04000000010000000200000003000000"
    }
  }
#-}
```

Command:
```console
$ mlir-opt resource.mlir --canonicalize
```

I ran the command on the commit above.

## Expected behaviour

The op is folded or left alone. `mlir/test/Dialect/Vector/canonicalize.mlir` has the same kind of constant on `vector.shuffle` (`@shuffle_1d_dense_resource`, "Ensure shuffle dense resource elements not crash").

## Actual behaviour

```
Casting.h:567: decltype(auto) llvm::cast(From &) [To = mlir::DenseElementsAttr, From = mlir::Attribute]: Assertion `isa<To>(Val) && "cast<Ty>() argument of incompatible type!"' failed.
```

It asserts as well when the source is the resource constant and the destination is a `dense` one.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `InsertStridedSliceConstantFolder`, `vector.insert_strided_slice dense_resource`, `canonicalize vector dense_resource`, `insert_strided_slice constant fold crash` on 2026-12-23; no report of this bug found.
- PR #150037 (merged) fixed the same cast in `ShuffleOp::fold`.

## AI Declaration

This bug was found by reading the code, at a place that an AI step of my automated MLIR testing tool had pointed to; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The pattern matches any two constants, excludes poison, and then casts both to `DenseElementsAttr`. A `DenseResourceElementsAttr` is not one:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/IR/VectorOps.cpp#L4423-L4424

**Possible fix direction:**

Use `dyn_cast` and do not match if it fails, as in PR #150037. As a local experiment I did that. Both inputs are then left alone, and the tests in `Dialect/Vector` and `Conversion/{VectorToLLVM,VectorToSCF}` still pass.

</details>
