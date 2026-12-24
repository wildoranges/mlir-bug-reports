> **Draft note (delete before filing).** F301, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 1: Flang compiles a valid OpenMP program without its `seq_cst` or `release` update, and fails on a valid `acquire` or `acq_rel` update. At first I had this only on hand-written MLIR; that Flang gets there was found while this draft was written.
> Against it: updates that do not change the value are unusual, and no execution with a wrong result was seen. A litmus test on x86 (store buffering, one million runs) showed none, and the specification does not clearly forbid that outcome for it, so do not claim one. The other failure, the compile error, needs no such argument.
> File it together with [the report on `atomic.capture`](atomic-update-canonicalization-breaks-atomic-capture.md) (F302, F303) and link them: it is the same function, but each has its own fix.
> The second cause of the `acq_rel` failure, named under "Actual behaviour", is a bug of the translation with [a report of its own](omp-atomic-acq-rel-read-write-translation.md) (F358).
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][OpenMP] Canonicalization of omp.atomic.update ignores memory_order (Flang drops a seq_cst or release update, and rejects valid acquire and acq_rel updates)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux
- Flang: built from `4c1d8c919dca` (2026-12-22), `Release` with assertions. The source files concerned are the same in both commits.

## Reproducer

`update.f90`:
```fortran
subroutine s(x)
  integer :: x
  !$omp atomic update seq_cst
  x = ior(x, 0)
end subroutine
```

`acquire.f90`:
```fortran
subroutine s(x)
  integer :: x
  !$omp atomic update acquire
  x = iand(x, 0)
end subroutine
```

Commands:
```console
$ flang -S -emit-llvm -O1 -fopenmp update.f90 -o -
$ flang -c -fopenmp -fopenmp-version=51 acquire.f90
```

`update.mlir` shows the first one without Flang:
```mlir
func.func @update(%x: memref<i32>) {
  %c0 = arith.constant 0 : i32
  omp.atomic.update memory_order(seq_cst) %x : memref<i32> {
  ^bb0(%old: i32):
    %new = arith.ori %old, %c0 : i32
    omp.yield(%new : i32)
  }
  return
}
```

```console
$ mlir-opt update.mlir --canonicalize
```

I ran the commands shown here and below on the commits above.

## Expected behaviour

The update keeps its synchronization, even if it does not change the value. OpenMP 5.0 (2.17.7) says: "If the write, update, or capture clause is specified and the release, acq_rel, or seq_cst clause is specified then the strong flush on entry to the atomic operation is also a release flush", and that these flushes "permit synchronization between the threads without the use of explicit flush directives". It makes no exception for an update that writes the old value. LLVM is careful here, too: InstCombine rewrites such an `atomicrmw` to `or 0` and keeps the operation with its ordering.

The second program compiles. OpenMP 5.1 allows `acquire` and `acq_rel` on an update, and so do Flang and the verifier of `omp.atomic.update`.

## Actual behaviour

The update is gone, at `-O0`, `-O1` and `-O2`:

```llvm
define void @s_(ptr noalias nofree readnone captures(none) %0) local_unnamed_addr #0 {
  ret void
}
```

With `ior(x, 1)` there is an `atomicrmw or ptr %0, i32 1 seq_cst`. `mlir-opt --canonicalize` also leaves an empty function. The same happens with `release`, `acquire` and `acq_rel`. Without a memory order or with `relaxed`, removing the update is fine.

The second program does not compile:

```
loc("acquire.f90":3:9): error: memory-order must not be acquire for atomic writes
error: Lowering to LLVM IR failed
```

With `acq_rel`, the LLVM verifier reports `Store cannot have Acquire ordering`, and no object is written. (This one has a second cause: a plain `!$omp atomic write acq_rel` fails in the same way with `-fopenmp-version=51`, because the write is translated to a store with `acq_rel`.)

I have not seen a wrong result in an execution; the missing synchronization is read from the output.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `omp.atomic.update canonicalize`, `AtomicUpdateOp isNoOp`, `flang atomic update seq_cst removed`, `omp.atomic.update memory_order`, `flang OpenMP atomic ior no-op`, `memory-order must not be acquire for atomic writes` on 2026-12-23; no report of this bug found.
- #191928 (closed) is a failure of `atomic capture` that comes from the same two rewrites. It was fixed in Flang only, for `x + 0` and `x - 0`.

## AI Declaration

This bug was found by reading the code, at a place that an AI step of my automated MLIR testing tool had pointed to; the tool itself did not reach it. The Fortran programs were written for this report. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The canonicalization erases an update that yields the old value, and turns one that yields another value into a write with the same memory order. It does not look at the order:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/OpenMP/IR/OpenMPDialect.cpp#L5551-L5562

Folding makes `x | 0` such an empty update and `x & 0` such a write. The upstream tests for these rewrites have no memory order.

**Possible fix direction:**

Erase the update only if it has no order or `relaxed`, and keep it if its order is not one that a write can have. As a local experiment I did that in `mlir-opt`. The inputs then keep their updates, and the tests in `Dialect/OpenMP`, `Conversion/OpenMPToLLVM` and `Target/LLVMIR` give the same result as before. I did not build Flang with it.

</details>
