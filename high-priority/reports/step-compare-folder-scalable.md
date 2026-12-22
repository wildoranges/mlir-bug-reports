# [fuzzer-found][mlir][vector] StepCompareFolder ignores that vector.step is scalable (--canonicalize folds comparisons of a vectorized linalg.index to a wrong constant)

## LLVM version and environment

- Commit: `4c1d8c919dca9542fa703245445f8c8523a44d61` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux
- Execution: the generated LLVM IR compiled by clang 18.1.8 for `aarch64-linux-gnu` with SVE and run under `qemu-aarch64 -cpu max` 6.2

## Reproducer

`repro.mlir`:
```mlir
func.func @first_four() -> vector<[4]xi1> {
  %c4 = arith.constant dense<4> : vector<[4]xindex>
  %step = vector.step : vector<[4]xindex>
  %cmp = arith.cmpi ult, %step, %c4 : vector<[4]xindex>
  return %cmp : vector<[4]xi1>
}
```

`linalg.mlir` writes 1 to the first four elements of a tensor and 2 to the rest. The upstream vectorizer turns it into the comparison above when it is asked for scalable vectors:
```mlir
func.func @below_four(%init: tensor<?xi32>) -> tensor<?xi32> {
  %c4 = arith.constant 4 : index
  %one = arith.constant 1 : i32
  %two = arith.constant 2 : i32
  %0 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%init : tensor<?xi32>) {
  ^bb0(%out: i32):
    %i = linalg.index 0 : index
    %c = arith.cmpi ult, %i, %c4 : index
    %s = arith.select %c, %one, %two : i32
    linalg.yield %s : i32
  } -> tensor<?xi32>
  return %0 : tensor<?xi32>
}
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["linalg.generic"]} in %root : (!transform.any_op) -> !transform.any_op
    transform.structured.vectorize %0 vector_sizes [[4]] : !transform.any_op
    transform.yield
  }
}
```

I ran the commands shown here and below on the commit above.

## Expected behaviour

`vector.step : vector<[4]xindex>` holds 0, 1, ..., `4 * vscale - 1`, so `step < 4` is only true for the first four elements. It must not fold to a constant.

## Actual behaviour

```console
$ mlir-opt repro.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt repro.mlir --canonicalize
module {
  func.func @first_four() -> vector<[4]xi1> {
    %cst = arith.constant dense<true> : vector<[4]xi1>
    return %cst : vector<[4]xi1>
  }
}
```

After vectorization the program is right. `--canonicalize` then makes it write 1 everywhere:

```console
$ mlir-opt linalg.mlir -transform-interpreter -test-transform-dialect-erase-schedule
# (excerpt of the output)
    %3 = vector.step : vector<[4]xindex>
    %4 = arith.cmpi ult, %3, %cst : vector<[4]xindex>
    %5 = arith.select %4, %cst_1, %cst_2 : vector<[4]xi1>, vector<[4]xi32>
$ mlir-opt linalg.mlir -transform-interpreter -test-transform-dialect-erase-schedule -canonicalize
# (excerpt of the output)
    %cst = arith.constant dense<1> : vector<[4]xi32>
    %1 = vector.mask %0 { vector.transfer_write %cst, %arg0[%c0] {in_bounds = [true]} : vector<[4]xi32>, tensor<?xi32> } : vector<[4]xi1> -> tensor<?xi32>
```

I ran a version without masks on emulated SVE, on a buffer of `4 * vscale` elements:

| vector length | without `--canonicalize` | with `--canonicalize` |
|---|---|---|
| 128 bits | `1 1 1 1` | `1 1 1 1` |
| 256 bits | `1 1 1 1 2 2 2 2` | `1 1 1 1 1 1 1 1` |
| 512 bits | `1 1 1 1`, then twelve `2` | sixteen `1` |

<details>
<summary>How it was run</summary>

`mlir-opt exec.mlir -transform-interpreter -test-transform-dialect-erase-schedule [-canonicalize] -convert-vector-to-scf -convert-scf-to-cf -expand-strided-metadata -finalize-memref-to-llvm -convert-vector-to-llvm=enable-arm-sve -convert-func-to-llvm -convert-arith-to-llvm -convert-cf-to-llvm -convert-ub-to-llvm -convert-index-to-llvm -reconcile-unrealized-casts | mlir-translate --mlir-to-llvmir > step.ll`, then (after renaming `llvm.stepvector` and removing syntax that clang 18 does not know) `clang --target=aarch64-linux-gnu -march=armv9-a+sve -O1 -ffreestanding -nostdlib -static harness.c step.ll -o step` and `qemu-aarch64 -cpu max,sve-max-vq=N ./step`. `exec.mlir`:

```mlir
func.func @below_four(%init: memref<?xi32>) {
  %c4 = arith.constant 4 : index
  %one = arith.constant 1 : i32
  %two = arith.constant 2 : i32
  linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%init : memref<?xi32>) {
  ^bb0(%out: i32):
    %i = linalg.index 0 : index
    %c = arith.cmpi ult, %i, %c4 : index
    %s = arith.select %c, %one, %two : i32
    linalg.yield %s : i32
  }
  return
}
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["linalg.generic"]} in %root : (!transform.any_op) -> !transform.any_op
    transform.structured.vectorize %0 vector_sizes [[4]] assume_dynamic_dims_match_vec_sizes : !transform.any_op
    transform.yield
  }
}
```

`harness.c`:

```c
// Freestanding: runs the vectorized loop once on 16 elements. The vector holds 4 * vscale elements.
void below_four(int *, int *, long, long, long);
void *memset(void *p, int v, unsigned long n) { for (volatile char *q = p; n--;) *q++ = v; return p; }
void *memcpy(void *d, const void *s, unsigned long n) { volatile char *q = d; const char *r = s; while (n--) *q++ = *r++; return d; }
static void put(const char *s, long n) {
  register long x8 __asm__("x8") = 64, x0 __asm__("x0") = 1; register const char *x1 __asm__("x1") = s; register long x2 __asm__("x2") = n;
  __asm__ volatile("svc 0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2) : "memory");
}
static int a[16];
void _start(void) {
  long n; __asm__("cntw %0" : "=r"(n)); // 32-bit elements in one vector = 4 * vscale
  if (n > 16) n = 16;
  below_four(a, a, 0, n, 1);
  for (long i = 0; i < n; i++) { char c[2] = {(char)('0' + a[i]), ' '}; put(c, 2); }
  put("\n", 1);
  register long x8 __asm__("x8") = 93, x0 __asm__("x0") = 0; __asm__ volatile("svc 0" : : "r"(x8), "r"(x0)); __builtin_unreachable();
}
```

</details>

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `StepCompareFolder`, `vector.step canonicalize scalable`, `vector.step cmpi scalable`, `vector.step scalable wrong`, `vector.step compared to constant` on 2026-12-22; no report of this bug found.
- The fold was added by PR #161615 (2025-10-02).
- Same class: #251394 (`transpose(broadcast)` fold, fixed by PR #252085).

## AI Declaration

This testcase was generated by an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The fold takes `getNumElements()` as the number of steps, which is the number for `vscale` = 1, and has no check for scalable vectors:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/Vector/IR/VectorOps.cpp#L8742-L8747

It uses that number for `ult`, `uge`, `ule`, `ugt`, `eq` and `ne`:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/Vector/IR/VectorOps.cpp#L8772-L8796

**Possible fix direction (hypothesis):**

Return a match failure when the step vector is scalable.

</details>
