> **Draft note (delete before filing).** F302 and F303, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> One report for both: the code is written twice, once for each dialect, but a change in the shared interface could repair both.
> High-priority condition 1 for F302 (OpenMP): Flang does not compile valid programs, at any optimization level. At first I had this only on hand-written MLIR and knew #191928, the same failure for `x + 0`, reported by a user and fixed in Flang in April 2026; other spellings still fail. F303 (OpenACC) alone would be mid: the lowering of Flang writes the input, but upstream Flang stops at "not yet implemented: OpenACC atomic directive" before it generates code.
> Against it: the update does not change the value, so such programs are unusual.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][OpenMP][OpenACC] Canonicalization of atomic.update makes the enclosing atomic.capture invalid (Flang rejects valid programs such as `x = ior(x, 0)` or `x = x * 1.0` in an atomic capture)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux
- Flang: built from `4c1d8c919dca` (2026-12-22), `Release` with assertions. The source files concerned are the same in both commits.

## Reproducer

`capture.f90`:
```fortran
subroutine s(x, v)
  integer :: x, v
  !$omp atomic capture
  v = x
  x = ior(x, 0)
  !$omp end atomic
end subroutine
```

```console
$ flang -c -fopenmp capture.f90
```

`omp.mlir`, the same without Flang:
```mlir
func.func @capture(%v: memref<i32>, %x: memref<i32>) {
  %c0 = arith.constant 0 : i32
  omp.atomic.capture {
    omp.atomic.read %v = %x : memref<i32>, memref<i32>, i32
    omp.atomic.update %x : memref<i32> {
    ^bb0(%old: i32):
      %new = arith.ori %old, %c0 : i32
      omp.yield(%new : i32)
    }
  }
  return
}
```

`acc.mlir`, for OpenACC:
```mlir
func.func @capture(%v: memref<i32>, %x: memref<i32>) {
  %c0 = arith.constant 0 : i32
  acc.atomic.capture {
    acc.atomic.read %v = %x : memref<i32>, memref<i32>, i32
    acc.atomic.update %x : memref<i32> {
    ^bb0(%old: i32):
      %new = arith.ori %old, %c0 : i32
      acc.yield %new : i32
    }
  }
  return
}
```

```console
$ mlir-opt omp.mlir --canonicalize
$ mlir-opt acc.mlir --canonicalize
```

I ran the commands shown here and below on the commits above.

## Expected behaviour

The program compiles, and the canonicalized IR is valid.

## Actual behaviour

Flang fails at `-O0`, `-O1` and `-O2`:

```
loc("capture.f90":3:9): error: expected three operations in atomic.capture region (one terminator, and two atomic ops)
error: Lowering to LLVM IR failed
```

Both `mlir-opt` commands report the same error for the `atomic.capture`. The update has been erased:

```mlir
"omp.atomic.capture"() ({
  "omp.atomic.read"(%arg1, %arg0) <{element_type = i32}> : (memref<i32>, memref<i32>) -> ()
  "omp.terminator"() : () -> ()
}) : () -> ()
```

Flang also fails with these updates in place of `x = ior(x, 0)`: `x = x * 1.0` (`real`), `x = x .and. .true.` (`logical`), `x = max(x, -2147483647-1)`, and `ior(x, flags)` where `flags` is a `parameter` with the value 0.

If the update always stores the same value, it becomes a write. With the update first (`x = iand(x, 0); v = x`), the capture is then a write followed by a read, which is not allowed either:

```
error: invalid sequence of operations in the capture region
```

This happens in both dialects, too.

For OpenACC, the lowering of Flang writes the same IR for the program with `!$acc` (`flang -fc1 -emit-hlfir -fopenacc`), and `fir-opt --canonicalize` fails on it. A complete compilation stops earlier, because Flang does not support OpenACC atomics yet.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `expected three operations in atomic.capture region`, `invalid sequence of operations in the capture region`, `flang atomic capture ior`, `omp.atomic.capture canonicalize`, `acc.atomic.capture canonicalize`, `acc.atomic.update canonicalize`, `flang openacc atomic capture` on 2026-12-23; no report of this bug found.
- #191928 (closed) is the same failure for `x = x + 0`. PR #192479 fixed it in Flang by folding `x + 0`, `0 + x` and `x - 0` for integers before the lowering. The canonicalization in MLIR was not changed, so the cases above still fail.
- #198769 (open) reports "invalid sequence of operations in the capture region" for a capture with array elements. There the lowering of Flang writes the invalid IR itself, before any canonicalization.

## AI Declaration

This bug was found by reading the code; an AI step of my automated MLIR testing tool had pointed to the place in the OpenMP dialect, and the tool itself did not reach it. The Fortran programs were written for this report. I know of no real program that hits it, except for the one in #191928. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`omp::AtomicUpdateOp::canonicalize` and `acc::AtomicUpdateOp::canonicalize` erase an update that yields the old value and turn one that yields another value into a write. Neither looks at the parent op:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/OpenMP/IR/OpenMPDialect.cpp#L5551-L5562

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/OpenACC/IR/OpenACC.cpp#L4322-L4335

The verifier of the capture asks for exactly two atomic operations in one of the allowed orders.

**Possible fix direction:**

Do not rewrite an update whose parent is an `atomic.capture`. `ACCSpecializeForHost.cpp` already skips atomics inside a capture in its patterns. As a local experiment I did that in both dialects. All MLIR inputs above are then canonicalized to valid IR, and the tests in `Dialect/OpenMP`, `Dialect/OpenACC`, `Conversion/{OpenMPToLLVM,OpenACCToSCF}` and `Target/LLVMIR` give the same result as before. I did not build Flang with it. The check could also go into `isNoOp` and `getWriteOpVal` of the interface that both dialects share.

</details>
