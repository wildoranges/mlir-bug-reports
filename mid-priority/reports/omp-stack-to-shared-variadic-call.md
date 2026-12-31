> **Draft note (delete before filing).** Draft, not filed. F084, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `--omp-stack-to-shared` is in Flang's OpenMP device pipeline and silently fails to promote an `llvm.alloca` passed as a variadic call argument (while promoting the same alloca passed as a fixed call argument). What is missing is a producer: Fortran does not emit variadic calls with stack arguments, and the wrong-result effect on a GPU device was not executed.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][OpenMP] omp-stack-to-shared misses allocas passed as variadic arguments to llvm.call

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`variadic_call.mlir`:
```mlir
module attributes {omp.is_target_device = true} {
  llvm.func @foo(%arg0: !llvm.ptr) attributes {omp.declare_target = #omp.declaretarget<device_type = any, capture_clause = to>}
  llvm.func @foov(i32, ...) attributes {omp.declare_target = #omp.declaretarget<device_type = any, capture_clause = to>}
  llvm.func @fixed(%n: i64) attributes {omp.declare_target = #omp.declaretarget<device_type = nohost, capture_clause = to>} {
    %a = llvm.alloca %n x i32 : (i64) -> !llvm.ptr
    llvm.call @foo(%a) : (!llvm.ptr) -> ()
    llvm.return
  }
  llvm.func @variadic(%n: i64, %k: i32) attributes {omp.declare_target = #omp.declaretarget<device_type = nohost, capture_clause = to>} {
    %a = llvm.alloca %n x i32 : (i64) -> !llvm.ptr
    llvm.call @foov(%k, %a) vararg(!llvm.func<void (i32, ...)>) : (i32, !llvm.ptr) -> ()
    llvm.return
  }
}
```

Command:
```console
$ mlir-opt variadic_call.mlir --omp-stack-to-shared
```

This is a hand-written input. `--omp-stack-to-shared` is used in Flang's OpenMP device pipeline (and the same helper `omp::allocaUsesRequireSharedMem` is used in OpenMP-to-LLVM-IR translation), but I found no frontend that emits a variadic `llvm.call` with a stack-allocated pointer argument in a device function. The bug is observed in the pass output; it was not executed on a GPU device.

## Expected behaviour

In both `@fixed` and `@variadic`, the pointer `%a` escapes to a callee that may run an `omp.parallel` region, so `--omp-stack-to-shared` promotes the `llvm.alloca` to `omp.alloc_shared_mem` (with a matching `omp.free_shared_mem`).

## Actual behaviour

`--omp-stack-to-shared` promotes the alloca in `@fixed` to shared memory, but leaves the alloca in `@variadic` on the thread-private stack:

```mlir
module attributes {omp.is_target_device = true} {
  llvm.func @foo(!llvm.ptr) attributes {omp.declare_target = #omp.declaretarget<device_type = any, capture_clause = to>}
  llvm.func @foov(i32, ...) attributes {omp.declare_target = #omp.declaretarget<device_type = any, capture_clause = to>}
  llvm.func @fixed(%arg0: i64) attributes {omp.declare_target = #omp.declaretarget<device_type = nohost, capture_clause = to>} {
    %0 = omp.alloc_shared_mem %arg0 x i32 : (i64) -> !llvm.ptr
    llvm.call @foo(%0) : (!llvm.ptr) -> ()
    omp.free_shared_mem [%arg0 x i32 : (i64)] %0 : !llvm.ptr
    llvm.return
  }
  llvm.func @variadic(%arg0: i64, %arg1: i32) attributes {omp.declare_target = #omp.declaretarget<device_type = nohost, capture_clause = to>} {
    %0 = llvm.alloca %arg0 x i32 : (i64) -> !llvm.ptr
    llvm.call @foov(%arg1, %0) vararg(!llvm.func<void (i32, ...)>) : (i32, !llvm.ptr) -> ()
    llvm.return
  }
}
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `"omp-stack-to-shared" variadic`, `"allocaUseRequiresSharedMem"`, `"stack-to-shared" vararg` on 2026-12-29; no report of this bug found.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`allocaUseRequiresSharedMem` checks whether a call escapes an alloca by testing membership in `CallOpInterface::getArgOperands()`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/OpenMP/Utils/Utils.cpp#L69-L77

However, `LLVM::CallOp::getArgOperands()` intentionally excludes variadic arguments (truncating `getOperandsPassedToCallee` to `varCalleeType->getNumParams()`):

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/LLVMIR/IR/LLVMCallOps.cpp#L323-L349

As a result, any alloca passed in the variadic tail of an `llvm.call` (or `llvm.invoke`) is missed by `allocaUsesRequireSharedMem`, affecting both `StackToSharedPass` and the callers in `OpenMPToLLVMIRTranslation.cpp`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/OpenMP/Transforms/StackToShared.cpp#L36
https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Target/LLVMIR/Dialect/OpenMP/OpenMPToLLVMIRTranslation.cpp#L2510

**Possible fix direction (not tried):**

In `allocaUseRequiresSharedMem`, handle `LLVM::CallOp` (and `LLVM::InvokeOp`) by checking all callee operands excluding the indirect callee pointer (or for any `CallOpInterface`, treat any operand other than an indirect callee value as potentially escaping to the callee).

</details>
