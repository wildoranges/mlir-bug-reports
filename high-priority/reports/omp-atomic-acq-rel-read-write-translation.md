> **Draft note (delete before filing).** F358, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 1: Flang fails on valid OpenMP programs, two of its own lowering tests among them. It is a regression: before PR #199636 (merged 2026-05-29) Flang replaced `acq_rel` itself.
> Against it: a clean error, not wrong code; it needs `-fopenmp-version=51` or later, while Flang's default is 3.1 and it warns that later versions are incomplete; Clang still rejects the two spellings by the rules of OpenMP 5.0, so do not write that Clang accepts them; no real program was found.
> F301 ([report](omp-atomic-update-canonicalization-ignores-memory-order.md)) is another bug: there the canonicalization turns an update into a write. With `acq_rel` that write then fails here.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][OpenMP] omp.atomic.read and omp.atomic.write with acq_rel are translated to a load or store with acq_rel, which LLVM rejects (Flang fails on valid programs from OpenMP 5.1 on)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux
- Flang: built from `4c1d8c919dca` (2026-12-22), `Release` with assertions

## Reproducer

`write.f90`:
```fortran
subroutine s(x, v)
  integer :: x, v
  !$omp atomic write acq_rel
  x = v
end subroutine
```

`read.f90`:
```fortran
subroutine s(x, v)
  integer :: x, v
  !$omp atomic read acq_rel
  v = x
end subroutine
```

Commands:
```console
$ flang -c -fopenmp -fopenmp-version=51 write.f90
$ flang -c -fopenmp -fopenmp-version=51 read.f90
```

`write.mlir` shows the first one without Flang:
```mlir
module attributes {omp.version = #omp.version<version = 51>} {
  llvm.func @write(%x: !llvm.ptr, %v: i32) {
    omp.atomic.write %x = %v memory_order(acq_rel) : !llvm.ptr, i32
    llvm.return
  }
}
```

```console
$ mlir-translate --mlir-to-llvmir write.mlir
```

I ran the commands on the commits above.

## Expected behaviour

The programs compile. The write becomes a store with `release` and the read a load with `acquire`.

OpenMP 5.1 (2.19.7) only says that a read must not have `release` and that a write must not have `acquire`; the restriction of OpenMP 5.0 on `acq_rel` is gone. It also says what the clause means there: for a write, `acq_rel` makes the flush on entry a release flush, and for a read it makes the flush on exit an acquire flush. Flang and the verifiers of the two ops follow this from version 5.1 on.

## Actual behaviour

```
Store cannot have Acquire ordering
  store atomic i32 %3, ptr %0 acq_rel, align 4
error: failed to create the LLVM module
```

```
Load cannot have Release ordering
  %omp.atomic.read = load atomic i32, ptr %0 acq_rel, align 4
error: failed to create the LLVM module
```

`mlir-translate` prints the first message for `write.mlir` and exits with 1. Versions 5.2 and 6.0 give the same. With `-fopenmp-version=50`, Flang uses `release` and `acquire`, and both programs compile.

The order does not have to be on the directive. `!$omp requires atomic_default_mem_order(acq_rel)` has the same effect on every plain `atomic read` and `atomic write` of the program unit.

Two tests of Flang contain such programs, `flang/test/Lower/OpenMP/atomic-mem-order-transform.f90` and `flang/test/Lower/OpenMP/requires-admo-acqrel.f90`. They expect `memory_order(acq_rel)` in the HLFIR and stop there; `flang -c` fails on both files with version 5.1.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `atomic write acq_rel flang`, `Store cannot have Acquire ordering`, `Load cannot have Release ordering`, `omp.atomic.write acq_rel`, `flang atomic_default_mem_order acq_rel`, `createAtomicWrite AcquireRelease` on 2026-12-23; no report of this bug found.
- PR #199636 (merged 2026-05-29) made Flang and the verifiers keep `acq_rel` from OpenMP 5.1 on. The translation was not changed for reads and writes.
- #199490 (closed) is the same error for `atomic capture`. The same PR fixed it.
- PR #245222 (merged 2026-11-24) removes the explicit flushes after atomic constructs and leaves the orderings alone. Its review names the same limit: `acq_rel` is not valid on a load or a store, and the author answers that, once Clang accepts `acq_rel` on reads and writes, "it should be narrowed to the appropriate half of the ordering", in a follow-up patch. Flang accepts it already.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The verifiers accept `acq_rel` on a read and a write from OpenMP 5.1 on:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/OpenMP/IR/OpenMPDialect.cpp#L5533-L5543

The translation passes the order on as it is, for the read and for the write:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Target/LLVMIR/Dialect/OpenMP/OpenMPToLLVMIRTranslation.cpp#L6446

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Target/LLVMIR/Dialect/OpenMP/OpenMPToLLVMIRTranslation.cpp#L6472

`OpenMPIRBuilder::createAtomicRead` and `createAtomicWrite` set it on the load or store without a check.

**Possible fix direction:**

Translate `acq_rel` to `Acquire` for a read and to `Release` for a write, either here or in the two functions of the `OpenMPIRBuilder`. PR #199636 added a helper with the mapping for loads (`TransformReleaseAcquireRelease` in `OMPIRBuilder.cpp`), and Clang has the same mapping for `requires` ("A write only releases and a read only acquires"). As a local experiment I did this in the translation. `write.mlir` then gives a store with `release`, and the LLVM dialect that Flang writes for the two tests is translated as well. The 2,699 upstream tests in `Conversion`, `Dialect`, `Target/LLVMIR`, `IR` and `Transforms` do not change because of it. I did not rebuild Flang.

</details>
