> **Draft note (delete before filing).** Draft, not filed. F076, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: three registered bufferization passes (`--optimize-allocation-liveness`, `--promote-buffers-to-stack`, `--buffer-loop-hoisting`) silently miscompile valid IR using `memref.distinct_objects` (all three confirmed by execution). What is missing is a producer: no pass in MLIR, Flang, IREE, onnx-mlir, or torch-mlir currently creates `memref.distinct_objects`.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][memref] memref.distinct_objects is invisible to BufferViewFlowAnalysis (use-after-free, dangling alloca, shared loop buffer)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

### Case 1: use-after-free in `--optimize-allocation-liveness`

`use_after_free.mlir`:
```mlir
func.func @main() {
  %c0 = arith.constant 0 : index
  %one = arith.constant 1.0 : f32
  %two = arith.constant 2.0 : f32
  %v42 = arith.constant 42.0 : f32
  %a = memref.alloc() : memref<16xf32>
  %b = memref.alloc() : memref<16xf32>
  linalg.fill ins(%one : f32) outs(%a : memref<16xf32>)
  linalg.fill ins(%two : f32) outs(%b : memref<16xf32>)
  %a2, %b2 = memref.distinct_objects %a, %b : memref<16xf32>, memref<16xf32>
  %c = memref.alloc() : memref<16xf32>
  linalg.fill ins(%v42 : f32) outs(%c : memref<16xf32>)
  %x = memref.load %a2[%c0] : memref<16xf32>
  %y = memref.load %b2[%c0] : memref<16xf32>
  vector.print %x : f32
  vector.print %y : f32
  %z = memref.load %c[%c0] : memref<16xf32>
  vector.print %z : f32
  return
}
```

### Case 2: returned stack buffer in `--promote-buffers-to-stack`

`promote_stack.mlir`:
```mlir
func.func private @make() -> memref<4xf32> {
  %one = arith.constant 1.0 : f32
  %a = memref.alloc() : memref<4xf32>
  linalg.fill ins(%one : f32) outs(%a : memref<4xf32>)
  %a2 = memref.distinct_objects %a : memref<4xf32>
  return %a2 : memref<4xf32>
}
func.func private @clobber() -> f32 {
  %v = arith.constant 9.0 : f32
  %t = memref.alloca() : memref<64xf32>
  linalg.fill ins(%v : f32) outs(%t : memref<64xf32>)
  %c0 = arith.constant 0 : index
  %r = memref.load %t[%c0] : memref<64xf32>
  return %r : f32
}
func.func @main() {
  %c0 = arith.constant 0 : index
  %m = call @make() : () -> memref<4xf32>
  %u = call @clobber() : () -> f32
  %pad = arith.constant 0.0 : f32
  %v = vector.transfer_read %m[%c0], %pad {in_bounds = [true]} : memref<4xf32>, vector<4xf32>
  vector.print %v : vector<4xf32>
  return
}
```

### Case 3: shared per-iteration buffer in `--buffer-loop-hoisting`

`loop_hoist.mlir`:
```mlir
func.func @main() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %c4 = arith.constant 4 : index
  %init = memref.alloc() : memref<4xf32>
  scf.for %i = %c0 to %c4 step %c1 {
    %f = arith.index_cast %i : index to i32
    %ff = arith.sitofp %f : i32 to f32
    memref.store %ff, %init[%i] : memref<4xf32>
  }
  %r = scf.for %it = %c0 to %c2 step %c1 iter_args(%prev = %init) -> (memref<4xf32>) {
    %n = memref.alloc() : memref<4xf32>
    scf.for %j = %c0 to %c4 step %c1 {
      %k = arith.subi %c3, %j : index
      %v = memref.load %prev[%k] : memref<4xf32>
      memref.store %v, %n[%j] : memref<4xf32>
    }
    %n2 = memref.distinct_objects %n : memref<4xf32>
    scf.yield %n2 : memref<4xf32>
  }
  %pad = arith.constant 0.0 : f32
  %v = vector.transfer_read %r[%c0], %pad {in_bounds = [true]} : memref<4xf32>, vector<4xf32>
  vector.print %v : vector<4xf32>
  return
}
```

Commands (with `LOWER="--convert-linalg-to-loops --convert-vector-to-scf --convert-scf-to-cf --convert-cf-to-llvm --convert-vector-to-llvm --finalize-memref-to-llvm --convert-arith-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts"` and `RUN="mlir-runner -e main -entry-point-result=void -O0 -shared-libs=$LLVM_BUILD/lib/libmlir_runner_utils.so,$LLVM_BUILD/lib/libmlir_c_runner_utils.so"`):
```console
$ mlir-opt use_after_free.mlir --buffer-deallocation-pipeline --optimize-allocation-liveness
$ mlir-opt use_after_free.mlir --buffer-deallocation-pipeline --optimize-allocation-liveness $LOWER | $RUN
$ mlir-opt promote_stack.mlir --promote-buffers-to-stack
$ mlir-opt promote_stack.mlir --promote-buffers-to-stack $LOWER | $RUN
$ mlir-opt loop_hoist.mlir --buffer-loop-hoisting
$ mlir-opt loop_hoist.mlir --buffer-loop-hoisting $LOWER | $RUN
```

These are hand-written inputs (using `memref.distinct_objects` in the documented way, on distinct allocations). No pass in MLIR, Flang, IREE, onnx-mlir, or torch-mlir currently creates `memref.distinct_objects`.

## Expected behaviour

`memref.distinct_objects` returns its operand memrefs unchanged (adding only a non-aliasing assumption between distinct operands), so each result aliases its corresponding operand:
- `use_after_free.mlir` keeps `%a` and `%b` alive until after the loads through `%a2` and `%b2`, printing `1`, `2`, `42`.
- `promote_stack.mlir` keeps `%a` as a heap `memref.alloc()` because it escapes `@make` through `%a2`, printing `( 1, 1, 1, 1 )`.
- `loop_hoist.mlir` keeps `%n` allocated per iteration because it escapes into `iter_args` through `%n2`, reversing `[0, 1, 2, 3]` twice and printing `( 0, 1, 2, 3 )`.

Running all three inputs without the corresponding buffer optimization pass produces those expected outputs.

## Actual behaviour

Because `BufferViewFlowAnalysis` does not see that each result of `memref.distinct_objects` aliases its corresponding operand, all three passes miscompile:

1. `--buffer-deallocation-pipeline --optimize-allocation-liveness` moves `memref.dealloc %alloc` and `memref.dealloc %alloc_2` immediately after `memref.distinct_objects`, before the loads through `%0#0` and `%0#1`:
   ```mlir
   %0:2 = memref.distinct_objects %alloc, %alloc_2 : memref<16xf32>, memref<16xf32>
   memref.dealloc %alloc_2 : memref<16xf32>
   memref.dealloc %alloc : memref<16xf32>
   %1 = memref.load %0#0[%c0] : memref<16xf32>
   %2 = memref.load %0#1[%c0] : memref<16xf32>
   ```
   Execution output:
   - Reference (`--buffer-deallocation-pipeline` only): `1`, `2`, `42`
   - With `--optimize-allocation-liveness`: `42`, `-4.7557e+10`, `42`

2. `--promote-buffers-to-stack` converts `%a` in `@make` to `memref.alloca()` and returns a dangling pointer to `@make`'s stack frame:
   ```mlir
   func.func private @make() -> memref<4xf32> {
     %cst = arith.constant 1.000000e+00 : f32
     %alloca = memref.alloca() : memref<4xf32>
     linalg.fill ins(%cst : f32) outs(%alloca : memref<4xf32>)
     %0 = memref.distinct_objects %alloca : memref<4xf32>
     return %0 : memref<4xf32>
   }
   ```
   Execution output:
   - Reference: `( 1, 1, 1, 1 )`
   - With `--promote-buffers-to-stack`: `( 9, 9, 9, 9 )`

3. `--buffer-loop-hoisting` hoists `%n = memref.alloc()` out of the outer `scf.for`, so the second iteration reverses the buffer in place over its own input:
   - Reference: `( 0, 1, 2, 3 )`
   - With `--buffer-loop-hoisting`: `( 0, 1, 1, 0 )`

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `"distinct_objects" BufferViewFlowAnalysis`, `"distinct_objects" ViewLikeOpInterface`, `"memref.distinct_objects"` on 2026-12-29; no report of this bug found.
- Related: PR #156913 introduced `memref.distinct_objects` with a `TODO` for `ViewLikeOpInterface`; PR #161533 taught `LocalAliasAnalysis` about `memref.distinct_objects`, but `BufferViewFlowAnalysis` was not updated.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`memref::DistinctObjectsOp` does not implement `ViewLikeOpInterface` (noted as a `TODO` because `ViewLikeOpInterface` supports only a single source/dest):

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/MemRef/IR/MemRefOps.td#L191-L196

`BufferViewFlowAnalysis::build` discovers operand-to-result buffer aliasing from `BufferViewFlowOpInterface` or `ViewLikeOpInterface`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Bufferization/Transforms/BufferViewFlowAnalysis.cpp#L103-L126

`MemRef`'s `BufferViewFlowOpInterface` external model registration currently registers only `ReallocOp`, omitting `DistinctObjectsOp`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/MemRef/Transforms/BufferViewFlowOpInterfaceImpl.cpp#L21-L48

**Possible fix direction (not tried):**

Register a `BufferViewFlowOpInterface` external model for `memref::DistinctObjectsOp` in `mlir/lib/Dialect/MemRef/Transforms/BufferViewFlowOpInterfaceImpl.cpp` whose `populateDependencies` links each `(operand, result)` pair via `registerDependenciesFn(operand, result)` (and `mayBeTerminalBuffer` returns `false`).

</details>
