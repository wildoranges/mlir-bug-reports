# [fuzzer-found][mlir][ArmNeon] convert-vector-to-llvm with enable-arm-i8mm/bf16 lowers vector.contract to MMLA without checking indexing maps or the combining kind (a vectorized linalg.matmul returns wrong values)

## LLVM version and environment

- Commit: `4c1d8c919dca9542fa703245445f8c8523a44d61` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux
- Execution: the generated LLVM IR compiled by clang 18.1.8 for `aarch64-linux-gnu` and run under `qemu-aarch64 -cpu max` 6.2

## Reproducer

`matmul.mlir`, a plain `linalg.matmul` that the upstream vectorizer turns into a `vector.contract` with the right-hand side map `(d0, d1, d2) -> (d2, d1)`:
```mlir
func.func @matmul(%a: memref<8x8xi8>, %b: memref<8x8xi8>, %c: memref<8x8xi32>) {
  linalg.matmul ins(%a, %b : memref<8x8xi8>, memref<8x8xi8>) outs(%c : memref<8x8xi32>)
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %matmul = transform.structured.match ops{["linalg.matmul"]} in %root : (!transform.any_op) -> !transform.any_op
    %func = transform.get_parent_op %matmul <isolated_from_above> : (!transform.any_op) -> !transform.any_op
    %0 = transform.structured.vectorize_children_and_apply_patterns %func : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
```

Commands:
```console
$ mlir-opt matmul.mlir -transform-interpreter -test-transform-dialect-erase-schedule
$ mlir-opt matmul.mlir -transform-interpreter -test-transform-dialect-erase-schedule --convert-vector-to-llvm='enable-arm-neon enable-arm-i8mm'
```

`max.mlir`, another way to hit it (the combining kind is not addition; the maps are the ones the pattern expects):
```mlir
func.func @vector_arm_neon_signed_signed(%lhs: vector<2x8xi8>, %rhs: vector<2x8xi8>, %acc : vector<2x2xi32>) -> vector<2x2xi32> {
  %lhs_extsi = arith.extsi %lhs : vector<2x8xi8> to vector<2x8xi32>
  %rhs_extsi = arith.extsi %rhs : vector<2x8xi8> to vector<2x8xi32>
  %res = vector.contract {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<maxsi>} %lhs_extsi, %rhs_extsi, %acc : vector<2x8xi32>, vector<2x8xi32> into vector<2x2xi32>
  return %res : vector<2x2xi32>
}
```

I ran the commands shown here and below on the commit above.

## Expected behaviour

The pattern should either transpose the right-hand side first or fail to match, so that the contraction is lowered by the generic patterns. `arm_neon.intr.smmla` computes sums of products of rows of both operands, so it only implements the maps `(d0, d2)`, `(d1, d2)`, `(d0, d1)` with an `add` kind.

## Actual behaviour

The vectorizer produces the usual matmul maps, and the lowering emits 16 `smmla` without transposing the right-hand side:

```console
$ mlir-opt matmul.mlir -transform-interpreter -test-transform-dialect-erase-schedule
# (excerpt of the output)
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
    %7 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %5, %6, %4 : vector<8x8xi32>, vector<8x8xi32> into vector<8x8xi32>
$ mlir-opt matmul.mlir -transform-interpreter -test-transform-dialect-erase-schedule --convert-vector-to-llvm='enable-arm-neon enable-arm-i8mm' | grep -c smmla
16
```

I multiplied an 8x8 matrix by the identity on (emulated) AArch64 and compared it with a scalar loop. With the Neon options, 63 of the 64 elements are wrong; without them, all are right:

| `--convert-vector-to-llvm` | wrong elements | row 0 of the result |
|---|---|---|
| `='enable-arm-neon enable-arm-i8mm'` | 63 of 64 | `-1 0 -14 0 0 -1 0 -14` |
| no options | 0 of 64 | `-11 -4 3 10 -6 1 8 -8` (expected) |

<details>
<summary>How it was run</summary>

`mlir-opt matmul.mlir -transform-interpreter -test-transform-dialect-erase-schedule --convert-vector-to-scf=full-unroll=true --convert-vector-to-llvm='enable-arm-neon enable-arm-i8mm' --convert-scf-to-cf --convert-ub-to-llvm --finalize-memref-to-llvm --convert-func-to-llvm=use-bare-ptr-memref-call-conv=1 --convert-arith-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts | mlir-translate --mlir-to-llvmir > matmul.ll`, then (after removing `nuw`, `captures(none)` and attribute groups that clang 18 does not parse) `clang --target=aarch64-linux-gnu -march=armv8.6-a+i8mm -O1 -ffreestanding -nostdlib -static harness.c matmul.ll -o matmul` and `qemu-aarch64 -cpu max ./matmul`. `harness.c`:

```c
// Freestanding: calls matmul once and compares it with a scalar loop.
typedef signed char i8; typedef int i32;
void matmul(i8 *, i8 *, i32 *);
void *memset(void *p, int v, unsigned long n) { for (volatile char *q = p; n--;) *q++ = v; return p; }
void *memcpy(void *d, const void *s, unsigned long n) { volatile char *q = d; const char *r = s; while (n--) *q++ = *r++; return d; }
static void put(const char *s, long n) {
  register long x8 __asm__("x8") = 64, x0 __asm__("x0") = 1; register const char *x1 __asm__("x1") = s; register long x2 __asm__("x2") = n;
  __asm__ volatile("svc 0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2) : "memory");
}
static void num(int v) { char b[16]; int i = 16, neg = v < 0; unsigned u = neg ? -v : v; do b[--i] = '0' + u % 10; while (u /= 10); if (neg) b[--i] = '-'; put(b + i, 16 - i); }
static i8 a[64], b[64]; static i32 c[64], want[64];
void _start(void) {
  for (int i = 0; i < 64; i++) { a[i] = (i * 7) % 23 - 11; b[i] = (i % 9 == 0); c[i] = want[i] = 0; } // b is the identity matrix
  matmul(a, b, c);
  int bad = 0;
  for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) { for (int k = 0; k < 8; k++) want[i * 8 + j] += a[i * 8 + k] * b[k * 8 + j]; bad += c[i * 8 + j] != want[i * 8 + j]; }
  put("wrong elements: ", 16); num(bad); put(" of 64\nrow 0 got: ", 18);
  for (int j = 0; j < 8; j++) { num(c[j]); put(" ", 1); }
  put("\nrow 0 want: ", 13);
  for (int j = 0; j < 8; j++) { num(want[j]); put(" ", 1); }
  put("\n", 1);
  register long x8 __asm__("x8") = 93, x0 __asm__("x0") = 0; __asm__ volatile("svc 0" : : "r"(x8), "r"(x0)); __builtin_unreachable();
}
```

</details>

`max.mlir` exits 0 and also becomes `smmla`, which adds the products instead of taking their maximum:

```console
$ mlir-opt max.mlir --convert-vector-to-llvm='enable-arm-neon enable-arm-i8mm'
# (excerpt of the output)
    %25 = arm_neon.intr.smmla %24, %12, %18 : vector<16xi8> to vector<4xi32>
```

Two parallel/reduction iterators with two 2-D operands (`r[i] = acc[i] + a[i]·b[i]`) also match. The accumulator then becomes poison, and with a sign-extended lhs and a zero-extended rhs the pattern asserts in `TransposeOp::build`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `LowerContractToNeonPatterns`, `vector.contract neon i8mm`, `vector.contract smmla`, `vector.contract bfmmla`, `arm_neon vector_contract_to_i8mm`, `enable-arm-i8mm`, `matmul neon i8mm wrong`, `vector.contract indexing maps ArmNeon` on 2026-12-22; no report of this bug found.
- Related: #145559 (open) discusses unifying the Neon and SVE FEAT_I8MM lowerings. The SVE patterns already check both the maps and the kind.

## AI Declaration

This testcase was generated by an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`VectorContractRewriter::matchAndInit` checks the iterator types, the ranks and that the K sizes agree, but neither `indexing_maps` nor `getKind()`. For a square right-hand side whose size is a multiple of 8 (4 for bf16), the untransposed operand passes the size check:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/ArmNeon/Transforms/LowerContractToNeonPatterns.cpp#L158-L200

The SVE counterpart rejects both cases:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/ArmSVE/Transforms/LowerContractToSVEPatterns.cpp#L247-L259

The same pattern set is behind `transform.apply_patterns.arm_neon.vector_contract_to_i8mm` and `..._to_bfmmla`.

**Possible fix direction (hypothesis):**

Add the same checks as in the SVE patterns, keeping the vector-matrix form with two iterators and a 1-D lhs that the Neon patterns support.

</details>
