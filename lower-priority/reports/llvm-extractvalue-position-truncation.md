> Draft, not filed. I do not plan to file it unless someone asks. F299.
> Lower: the input is invalid, and no program has a reason to contain such an index. The right result is an error message. The case of the struct is new; at first I had it only from reading.

# [fuzzer-found][mlir][llvm] llvm.extractvalue and llvm.insertvalue compare only 32 bits of the position with the bounds (assertion for structs, another element for arrays)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`struct.mlir`:
```mlir
llvm.func @f(%a: !llvm.struct<(f64, f64)>) -> f64 {
  %0 = llvm.extractvalue %a[4294967296] : !llvm.struct<(f64, f64)>
  llvm.return %0 : f64
}
```

`array.mlir`:
```mlir
llvm.func @f(%a: !llvm.array<2 x f64>) -> f64 {
  %0 = llvm.extractvalue %a[4294967296] : !llvm.array<2 x f64>
  llvm.return %0 : f64
}
```

Commands:
```console
$ mlir-opt struct.mlir
$ mlir-translate --mlir-to-llvmir array.mlir
```

I ran the commands on the commit above.

## Expected behaviour

An error, as for the position 2: "position out of bounds: 2".

## Actual behaviour

The first command asserts while it reads the op:

```
ArrayRef.h:247: const T &llvm::ArrayRef<mlir::Type>::operator[](size_t) const [T = mlir::Type]: Assertion `Index < Length && "Invalid index!"' failed.
```

Without assertions this would be an access out of bounds; I read this from the code.

The second one succeeds and takes element 0:

```llvm
  %2 = extractvalue [2 x double] %0, 0
```

`llvm.insertvalue %x, %a[4294967297]` on the array is accepted, too, and writes element 1.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `llvm.extractvalue position out of bounds`, `getInsertExtractValueElementType` on 2026-12-23; no report of this bug found.
- #239738 (closed) was an `llvm.extractvalue` with the position −1 from the lowering of `vector.shuffle`.

## AI Declaration

A solver query of my automated MLIR testing tool listed verifiers that put a size into a narrower type; this bug was then found by reading the code of one of them. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The position is an `int64_t`. The check casts it to `unsigned`, and for a struct the full value is then the index:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/LLVMIR/IR/LLVMAggregateOps.cpp#L46-L57

The translation to LLVM IR truncates again:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.cpp#L63-L66

**Possible fix direction:**

Compare 64 bits in both checks. As a local experiment I did that. The position is then reported as out of bounds, and the tests in `Dialect/LLVMIR` and `Target/LLVMIR` give the same result as before.

</details>
