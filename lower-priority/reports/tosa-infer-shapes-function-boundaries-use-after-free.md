> Draft, not filed. I do not plan to file it unless someone asks. F276.
> Lower because the option is off by default and nothing was found that turns it on. Same function and option as [F274](tosa-infer-shapes-function-boundaries-result-types.md), with a different fix; file them together.

# [fuzzer-found][mlir][tosa] tosa-infer-shapes with convert-function-boundaries uses a tensor.cast after free when a value is returned twice

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`return-twice.mlir`:
```mlir
func.func @f(%a: tensor<4xf32>) -> (tensor<*xf32>, tensor<*xf32>) {
  %0 = tosa.log %a : (tensor<4xf32>) -> tensor<*xf32>
  return %0, %0 : tensor<*xf32>, tensor<*xf32>
}
```

Command:
```console
$ valgrind mlir-opt return-twice.mlir --mlir-disable-threading --pass-pipeline='builtin.module(func.func(tosa-infer-shapes{convert-function-boundaries}))'
```

I ran the commands on the commit above. For valgrind I used a copy of `mlir-opt` without debug information (`strip --strip-debug`), because valgrind 3.18.1 could not read it. The option is off by default.

## Expected behaviour

No memory errors, as with a function that returns the value once.

## Actual behaviour

Without valgrind, this small input gives the right output with exit code 0. valgrind reports 19 errors, among them:

```
Invalid read of size 8
   by TosaInferShapes::runOnOperation()
 Address 0xe66c0c0 is 0 bytes inside a block of size 128 free'd
   by llvm::iplist_impl<...>::erase(...)
   by TosaInferShapes::convertFunctionReturnTypes(...)
 Block was alloc'd at
   by mlir::tensor::CastOp::create(...)
Invalid free() / delete / delete[] / realloc()
```

(The stacks are shortened.) If each value is returned once, there are 0 errors.

With eight values that are each returned twice, `mlir-opt` crashes without valgrind (glibc 2.35):

```console
$ python3 -c "
t = ', '.join(['tensor<*xf32>'] * 16)
print('func.func @f(%a: tensor<4xf32>) -> (' + t + ') {')
for i in range(8): print(f'  %{i} = tosa.log %a : (tensor<4xf32>) -> tensor<*xf32>')
print('  return ' + ', '.join(f'%{i}, %{i}' for i in range(8)) + ' : ' + t)
print('}')" > eight.mlir
$ mlir-opt eight.mlir --pass-pipeline='builtin.module(func.func(tosa-infer-shapes{convert-function-boundaries}))'
double free or corruption (!prev)
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `tosa-infer-shapes double free`, `TosaInferShapes use after free`, `TosaInferShapes erase cast`, `TosaInferShapes crash` on 2026-12-22; no report of this bug found.
- PR #178418 added the option.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

One `tensor.cast` is shared by all uses of a value. `convertFunctionReturnTypes` adds it to `maybeDeadCasts` once per returned operand, so it is in the list twice. The first iteration erases it, and the second one reads it again in `use_empty()`:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Tosa/Transforms/TosaInferShapes.cpp#L389-L414

**Possible fix direction:**

Keep every cast once. As a local experiment I made `maybeDeadCasts` a `SetVector`. valgrind then reports 0 errors, the second input no longer crashes, and the tests in `Dialect/Tosa` still pass.

</details>
