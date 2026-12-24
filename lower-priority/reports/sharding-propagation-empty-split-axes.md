> Draft, not filed. I do not plan to file it unless someone asks. F292.
> Lower: the IR is fine in memory, and `shard-partition` in the same process accepts it. Only writing it out and reading it back fails, and nothing was found that does so between the two passes. The op description says that an empty list cannot be parsed, and a CHECK line of an upstream test expects the empty list, so the authors have seen this output.

# [fuzzer-found][mlir][shard] sharding-propagation writes split_axes = [] for a rank-0 tensor, which cannot be parsed

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`sum.mlir`:
```mlir
shard.grid @grid(shape = 2)
func.func @sum(%arg0: tensor<6xi32>, %init: tensor<i32>) -> tensor<i32> {
  %sharding = shard.sharding @grid split_axes = [[0]] : !shard.sharding
  %in = shard.shard %arg0 to %sharding annotate_for_users : tensor<6xi32>
  %0 = linalg.reduce { arith.addi } ins(%in : tensor<6xi32>) outs(%init : tensor<i32>) dimensions = [0]
  return %0 : tensor<i32>
}
```

Commands:
```console
$ mlir-opt sum.mlir --pass-pipeline='builtin.module(func.func(sharding-propagation))' -o out.mlir
$ mlir-opt out.mlir
```

The same happens with the unmodified upstream tests `@test_reduce_0d` of `mlir/test/Dialect/Shard/partition.mlir` and `forward-sharding-propagation.mlir`. I ran the commands on the commit above.

## Expected behaviour

The output of the first command can be read again.

## Actual behaviour

The first command succeeds. Its output has

```mlir
    %sharding_0 = shard.sharding @grid split_axes = [] : !shard.sharding
```

and the second command fails:

```
out.mlir:6:54: error: expected '['
out.mlir:6:54: error: custom op 'shard.sharding' failed to parse Shard_GridAxesArrayAttr parameter 'axes' which is to be a `::llvm::ArrayRef<GridAxesAttr>`
```

With `--emit-bytecode`, reading fails with the same message.

The description of `shard.sharding` says two things about this case: "The outer array's maximum size is the `rank` of the related tensor", which is 0 here, and "Currently, there must be at least one sub-array present in axes, even if it's empty. Otherwise, a parsing error will occur."

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `sharding-propagation split_axes`, `GridAxesArray`, `shard.sharding empty split_axes parse` on 2026-12-23; no report of this bug found.
- #247579 and PR #247957 (both open) are about an empty group inside `split_axes` in `convert-shard-to-mpi`.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

Two places build the empty list: the one for the operands returns a sharding with only the grid for a rank-0 tensor, and the one for the results creates one entry for each dimension:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Shard/Interfaces/ShardingInterface.cpp#L419-L421

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Shard/Interfaces/ShardingInterface.cpp#L391-L406

The attribute prints the empty list, but its parameter is an `ArrayRefParameter`, and `AttrTypeBase.td` says that such parameters "cannot be parsed when empty":

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/include/mlir/Dialect/Shard/IR/ShardBase.td#L86

**Possible fix direction:**

Use `OptionalArrayRefParameter`, or write `[[]]` for rank 0 in both places. As a local experiment I did the second. The output can then be read again, and of the tests in `Dialect/Shard` only `forward-sharding-propagation.mlir` fails, because it expects `split_axes = []`.

</details>
