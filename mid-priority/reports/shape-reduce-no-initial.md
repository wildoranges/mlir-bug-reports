> **Draft note (delete before filing).** Draft, not filed. F531, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: legal `shape.reduce` op accepted by its own parser, verifier, and `convert-shape-to-std` lowering prints custom assembly that cannot be parsed back; no existing pass was seen to emit zero-init `shape.reduce`.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][shape] shape.reduce with no initial values prints unparseable assembly

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`no-init.mlir`:
```mlir
func.func @f(%s: !shape.shape) {
  shape.reduce(%s) : !shape.shape {
  ^bb0(%i: index, %d: !shape.size):
    shape.yield
  }
  return
}
```

Command:
```console
$ mlir-opt no-init.mlir
$ mlir-opt no-init.mlir | mlir-opt
```

The same failure occurs with an extent tensor (`tensor<?xindex>` with `%d: index`), which also lowers cleanly via `mlir-opt --convert-shape-to-std` to an `scf.for` with no `iter_args`.

## Expected behaviour

Printing a verified `shape.reduce` with zero initial values produces assembly that `mlir-opt` can parse back to the same IR (without a trailing comma, matching what `ReduceOp::parse` accepts on input). With one initial value, printing and re-parsing round-trip cleanly.

## Actual behaviour

`mlir-opt no-init.mlir` prints a trailing comma after `%arg0`:
```mlir
module {
  func.func @f(%arg0: !shape.shape) {
    shape.reduce(%arg0, ) : !shape.shape {
    ^bb0(%arg1: index, %arg2: !shape.size):
      shape.yield
    }
    return
  }
}
```

Piping that output back into `mlir-opt` fails (exit 1):
```
<stdin>:3:24: error: expected SSA operand
    shape.reduce(%arg0, ) : !shape.shape {
                       ^
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `"shape.reduce" print OR parse`, `"shape.reduce" initVals OR "initial"`, `ReduceOp::print Shape`, and `"shape.reduce" "expected SSA operand"` on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`Shape_ReduceOp` declares `initVals` and `result` as `Variadic<AnyType>`, and `ReduceOp::parse` parses the parenthesized operand list and resolves `ArrayRef(operands).drop_front()` as `initVals`, accepting a single operand with no trailing comma:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Shape/IR/Shape.cpp#L2047-L2063

However, `ReduceOp::print` unconditionally prints `", "` between `getShape()` and `getInitVals()`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Shape/IR/Shape.cpp#L2077-L2084

When `getInitVals()` is empty, this emits `shape.reduce(%arg0, )`, which `parseOperandList` rejects on re-parse.

**Possible fix direction (not tried):**

In `ReduceOp::print`, print `", "` and `getInitVals()` only when `!getInitVals().empty()`.

</details>
