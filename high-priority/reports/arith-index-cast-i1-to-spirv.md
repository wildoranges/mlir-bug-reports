> **Draft note (delete before filing).** F266, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High: a production conversion gives a wrong value, shown by execution on the CPU (through `--convert-spirv-to-llvm`), not on a SPIR-V device. **Say first that the upstream tests expect the current output** (six CHECK lines); the report explains why the conversion should change and not the documentation.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][SPIR-V] convert-arith-to-spirv treats arith.index_cast on i1 as unsigned (true becomes 1 instead of -1, and 2 becomes true)

## LLVM version and environment

- Commit: `4c1d8c919dca9542fa703245445f8c8523a44d61` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`repro.mlir`:
```mlir
func.func @from_i1(%b: i1) -> index {
  %0 = arith.index_cast %b : i1 to index
  return %0 : index
}
func.func @to_i1(%i: index) -> i1 {
  %0 = arith.index_cast %i : index to i1
  return %0 : i1
}
```

`mask.mlir` computes the length of a mask in the way the upstream vector linearization writes `vector.create_mask %rows, %cols : vector<1x16xi1>` (`@linearize_create_mask` in `mlir/test/Dialect/Vector/linearize.mlir`):
```mlir
// The number of set lanes of vector.create_mask %rows, %cols : vector<1x16xi1>,
// computed as populateVectorLinearizeBasePatterns does it.
func.func @lanes(%rows: i32, %cols: i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %cmp = arith.cmpi sgt, %rows, %c0 : i32
  %all = arith.index_cast %cmp : i1 to index
  %n = arith.index_cast %cols : i32 to index
  %lanes = arith.andi %all, %n : index
  %r = arith.index_cast %lanes : index to i32
  return %r : i32
}
func.func @main() -> i32 {
  %c1 = arith.constant 1 : i32
  %c16 = arith.constant 16 : i32
  %0 = call @lanes(%c1, %c16) : (i32, i32) -> i32
  return %0 : i32
}
```

`extsi.mlir` is `@indexCastOfSignExtend` from `mlir/test/Dialect/Arith/canonicalize.mlir` with `i1` instead of `i8`:
```mlir
func.func @indexCastOfSignExtend(%arg0: i1) -> index {
  %ext = arith.extsi %arg0 : i1 to i16
  %idx = arith.index_cast %ext : i16 to index
  return %idx : index
}
```

Commands:
```console
$ mlir-opt repro.mlir --convert-arith-to-spirv
$ mlir-opt mask.mlir --convert-arith-to-spirv --convert-func-to-spirv --convert-spirv-to-llvm --reconcile-unrealized-casts | mlir-runner -e main -entry-point-result=i32
$ mlir-opt extsi.mlir --convert-arith-to-spirv
$ mlir-opt extsi.mlir --canonicalize --convert-arith-to-spirv
```

I ran the commands shown here and below on the commit above.

## Expected behaviour

The description of `arith.index_cast` says: "If casting to a wider integer, the value is sign-extended. If casting to a narrower integer, the value is truncated." So `true` becomes -1, and `2` becomes `false`. `arith.index_castui` is the op that zero-extends.

The rest of the dialect follows this: the folder (`dense<true> : vector<1xi1>` folds to `dense<-1>`), the canonicalization `index_cast(extsi(x)) -> index_cast(x)`, the integer range inference, and `--convert-arith-to-llvm`. `ArithToEmitC.cpp` says so for the other direction: "arith semantics want truncation, whereas (bool)(v) is equivalent to (v != 0)".

**The upstream tests expect the current output**: six CHECK lines in `mlir/test/Conversion/ArithToSPIRV/arith-to-spirv.mlir` (lines 936, 945, 953, 962, 972 and 981). They came with PRs #155729 and #156031, which added the two patterns because `spirv.SConvert` does not accept booleans. The reviews do not discuss the sign.

## Actual behaviour

```console
$ mlir-opt repro.mlir --convert-arith-to-spirv
# (excerpt of the output)
    %0 = spirv.Select %arg0, %cst1_i32, %cst0_i32 : i1, i32
    %1 = spirv.INotEqual %cst0_i32, %0 : i32
```

The mask gets no lanes instead of 16:

```console
$ mlir-opt mask.mlir --convert-arith-to-spirv --convert-func-to-spirv --convert-spirv-to-llvm --reconcile-unrealized-casts | mlir-runner -e main -entry-point-result=i32
0
$ mlir-opt mask.mlir --convert-to-llvm | mlir-runner -e main -entry-point-result=i32
16
```

A canonicalization that is valid for the documented meaning changes the result:

```console
$ mlir-opt extsi.mlir --convert-arith-to-spirv
# (excerpt of the output)
    %0 = spirv.Select %arg0, %cst-1_i32, %cst0_i32 : i1, i32
$ mlir-opt extsi.mlir --canonicalize --convert-arith-to-spirv
# (excerpt of the output)
    %0 = spirv.Select %arg0, %cst1_i32, %cst0_i32 : i1, i32
```

I have not run the SPIR-V on a device.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `arith.index_cast i1 spirv`, `IndexCastIndexI1Pattern`, `BoolToValuePattern`, `convert-arith-to-spirv index_cast` on 2026-12-22; no report of this bug found.
- PRs #155729 and #156031 (2025-09) added the two patterns. PR #203247 (2026-06, NFC) merged the first one into `BoolToValuePattern`.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The pattern for `i1` sources selects 1 or 0. This is right for `arith.extui` and `arith.uitofp`, but it is also registered for `arith.index_cast`:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Conversion/ArithToSPIRV/ArithToSPIRV.cpp#L802-L824

The other direction compares with 0 instead of taking the lowest bit:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Conversion/ArithToSPIRV/ArithToSPIRV.cpp#L902-L921

**Possible fix direction (hypothesis):**

Select all ones for `i1` sources, as `ExtSII1Pattern` does, and mask with 1 before the comparison, as `TruncII1Pattern` does. Update the six CHECK lines.

</details>
