> Draft, not filed. I do not plan to file it unless someone asks.

# [fuzzer-found][mlir][openacc] OpenACC verifiers accept negative segment sizes (waitOperandsSegments, numGangsSegments); printing the op then asserts

## LLVM version and environment

- Commit: `f4f536f5fc51d874a6815f5817f2976296295aaa` (2026-12-20)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

**About the input:** the custom syntax cannot express it, because it computes the segment sizes by counting operands;
it has to be written in generic form. `acc.serial` has one wait operand and two device types, with
`waitOperandsSegments = array<i32: -1, 2>`.

`repro.mlir`:
```mlir
"builtin.module"() ({
  "func.func"() <{function_type = (i32) -> (), sym_name = "s"}> ({
  ^bb0(%arg0: i32):
    "acc.serial"(%arg0) <{hasWaitDevnum = [false, false], operandSegmentSizes = array<i32: 0, 1, 0, 0, 0, 0, 0, 0>, waitOnly = [], waitOperandsDeviceType = [#acc.device_type<none>, #acc.device_type<nvidia>], waitOperandsSegments = array<i32: -1, 2>}> ({
      "acc.yield"() : () -> ()
    }) : (i32) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()
```

`parallel.mlir` does the same with `numGangsSegments` of `acc.parallel`:
```mlir
"builtin.module"() ({
  "func.func"() <{function_type = (i32, i32) -> (), sym_name = "p"}> ({
  ^bb0(%arg0: i32, %arg1: i32):
    "acc.parallel"(%arg1, %arg0) <{hasWaitDevnum = [false], numGangsDeviceType = [#acc.device_type<none>, #acc.device_type<nvidia>], numGangsSegments = array<i32: -1, 2>, operandSegmentSizes = array<i32: 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0>, waitOnly = [], waitOperandsDeviceType = [#acc.device_type<none>], waitOperandsSegments = array<i32: 1>}> ({
      "acc.yield"() : () -> ()
    }) : (i32, i32) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()
```

Commands:
```console
$ mlir-opt repro.mlir --mlir-print-op-generic -o /dev/null && echo verifies
$ mlir-opt repro.mlir
$ mlir-opt parallel.mlir --mlir-print-op-generic -o /dev/null && echo verifies
$ mlir-opt parallel.mlir
```

I ran these commands on the commit above.

## Expected behaviour

The verifier should reject a negative segment size. The well-formed op prints normally (`base.mlir` is
`acc.serial wait({%a : i32})` in custom syntax):

```console
$ mlir-opt base.mlir
module {
  func.func @s(%arg0: i32) {
    acc.serial wait({%arg0 : i32}) {
      acc.yield
    }
    return
  }
}

```

## Actual behaviour

Both ops verify, and printing them in the custom format aborts in the printer:

```console
$ mlir-opt repro.mlir --mlir-print-op-generic -o /dev/null && echo verifies
verifies
$ mlir-opt repro.mlir
mlir-opt: .../llvm/include/llvm/ADT/Sequence.h:309: llvm::iota_range<int>::iota_range(T, T, bool) [T = int]: Assertion `Begin <= End && "Begin must be less or equal to End."' failed.
...
#17 ... printWaitClause(mlir::OpAsmPrinter&, mlir::Operation*, mlir::OperandRange, mlir::TypeRange, std::optional<mlir::ArrayAttr>, std::optional<mlir::detail::DenseArrayAttrImpl<int> >, std::optional<mlir::ArrayAttr>, std::optional<mlir::ArrayAttr>) OpenACC.cpp:2383:5
#18 ... mlir::acc::SerialOp::print(mlir::OpAsmPrinter&) OpenACCOps.cpp.inc:58584:16
$ mlir-opt parallel.mlir --mlir-print-op-generic -o /dev/null && echo verifies
verifies
$ mlir-opt parallel.mlir
mlir-opt: .../llvm/include/llvm/ADT/Sequence.h:309: llvm::iota_range<int>::iota_range(T, T, bool) [T = int]: Assertion `Begin <= End && "Begin must be less or equal to End."' failed.
...
#17 ... printNumGangs(mlir::OpAsmPrinter&, mlir::Operation*, mlir::OperandRange, mlir::TypeRange, std::optional<mlir::ArrayAttr>, std::optional<mlir::detail::DenseArrayAttrImpl<int> >) OpenACC.cpp:2195:3
#18 ... mlir::acc::ParallelOp::print(mlir::OpAsmPrinter&) OpenACCOps.cpp.inc:46159:15
```

A negative `waitOperandsSegments` on `acc.parallel` aborts in `printWaitClause` the same way.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: Searched open and closed `llvm/llvm-project` issues and PRs for `waitOperandsSegments`, `verifyDeviceTypeAndSegmentCountMatch`, `printWaitClause`, `acc.serial wait`, `openacc segment negative`, `"Begin must be less or equal to End"`, `openacc verifier crash` and `OpenACC printer crash` on 2026-12-20; no duplicate found.
- Related, different cause: PR #137263 (merged, fixed the printing of a keyword-only `wait` after `device_type`).

## AI Declaration

This testcase was generated by an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`verifyDeviceTypeAndSegmentCountMatch` adds the `int32_t` segment sizes into a `std::size_t` and only compares the sum
with the number of operands; a negative size is not rejected, so -1 + 2 matches one operand:

https://github.com/llvm/llvm-project/blob/f4f536f5fc51d874a6815f5817f2976296295aaa/mlir/lib/Dialect/OpenACC/IR/OpenACC.cpp#L1839-L1863

The custom printers iterate over `llvm::seq<int32_t>(0, size)` for each segment, and `iota_range` asserts
`Begin <= End`:

https://github.com/llvm/llvm-project/blob/f4f536f5fc51d874a6815f5817f2976296295aaa/mlir/lib/Dialect/OpenACC/IR/OpenACC.cpp#L2386-L2393

The same check is used for `num_gangs`, `wait`, `gang` and `tile` of several ops (calls at `OpenACC.cpp:1879`,
`:1884`, `:2724`, `:2910`, `:2915`, `:3334`, `:3391`, `:4954`), and the same printing loop appears at `:2198`, `:2261`
and `:3236`.

**Possible fix direction (hypothesis):**

Reject negative segment sizes in `verifyDeviceTypeAndSegmentCountMatch`.

</details>
