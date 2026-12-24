> Draft, not filed. I do not plan to file it unless someone asks. F298.
> Lower: the widths are unrealistic (2^31 bits and more).

# [fuzzer-found][mlir][smt] The verifier of smt.bv.repeat divides by zero for a width that is a multiple of 2^32

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`repeat.mlir`:
```mlir
func.func @repeat(%x: !smt.bv<4294967296>) {
  %0 = smt.bv.repeat 2 times %x : !smt.bv<4294967296>
  return
}
```

Command:
```console
$ mlir-opt repeat.mlir
```

No pass is needed. The input follows `@repeat_result_type_bitwidth_too_large` of `mlir/test/Dialect/SMT/bitvector-errors.mlir` with another width. I ran the commands on the commit above.

## Expected behaviour

The op verifies. The width of `!smt.bv` is an `int64_t` that only has to be positive, and the parser of `smt.bv.repeat` accepts results of up to 63 bits of width ("Make sure no assertions can trigger and no silent overflows can happen").

## Actual behaviour

`mlir-opt` dies with SIGFPE (exit code 136 on x86_64), with or without assertions. Other widths:

| input width | result |
|---|---|
| 2147483647 | accepted, and the output can be read again |
| 2147483648 | accepted, but printed as `smt.bv.repeat 0 times`, which cannot be read again ("integer must be positive") |
| 4294967295 | rejected: "result bit-vector width must be a multiple of the input bit-vector width" |
| 4294967296 | division by zero |

The verifier of `smt.bv.extract` truncates as well. It rejects this op with "the input width is only 0":

```mlir
%0 = smt.bv.extract %x from 20 : (!smt.bv<4294967296>) -> !smt.bv<16>
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `smt.bv.repeat`, `smt.bv.extract width` on 2026-12-23; no report of this bug found.
- [F297](vector-transfer-verifier-division-by-zero.md) of the same list is the same mistake in the verifier of the vector transfers.

## AI Declaration

This bug was found by reading the code while I was checking a similar one (F297) that a solver query of my automated MLIR testing tool had led to; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The widths are stored in `unsigned` in the verifier and in `getCount`, which the printer uses, and in `build`:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/SMT/IR/SMTOps.cpp#L190-L210

`ExtractOp::verify` does the same:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/SMT/IR/SMTOps.cpp#L160-L168

**Possible fix direction:**

Use `int64_t` in these places. As a local experiment I did that. All widths above are then accepted and can be read again, and the tests in `Dialect/SMT` and `Target/SMTLIB` still pass.

</details>
