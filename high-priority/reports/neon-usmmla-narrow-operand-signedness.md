> **Draft note (delete before filing).** F300, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 3: a registered pass silently gives a wrong result, shown by execution, and the upstream vectorizer produces the input from a `linalg.generic`. Same file as F243 (#255127, filed), another cause; cite it.
> Against it: both options of the pass are off by default, only operands narrower than 8 bits in a mixed-sign product are affected, and the program is hand-written. IREE turns the patterns on for AArch64 targets with i8mm, and its pass alone writes the same wrong extension, but four whole compilations of such a matmul (`iree-compile`, `+i8mm`) did not get there: it tiles the reduction dimension by 4, and the pattern needs a multiple of 8. So do not name IREE as affected.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][ArmNeon] convert-vector-to-llvm with enable-arm-i8mm extends operands narrower than 8 bits with the wrong sign when it lowers a mixed-sign vector.contract to usmmla (wrong values)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux
- Execution: the generated LLVM IR compiled by clang 18.1.8 for `aarch64-linux-gnu` and run under `qemu-aarch64 -cpu max` 6.2

## Reproducer

`matmul.mlir`, a product of unsigned 4-bit and signed 8-bit integers that the upstream vectorizer turns into a `vector.contract`:
```mlir
func.func @matmul(%a: tensor<2x8xi4>, %b: tensor<2x8xi8>, %init: tensor<2x2xi32>) -> tensor<2x2xi32> {
  %0 = linalg.generic {
      indexing_maps = [affine_map<(i, j, k) -> (i, k)>, affine_map<(i, j, k) -> (j, k)>, affine_map<(i, j, k) -> (i, j)>],
      iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%a, %b : tensor<2x8xi4>, tensor<2x8xi8>) outs(%init : tensor<2x2xi32>) {
  ^bb0(%x: i4, %y: i8, %acc: i32):
    %xe = arith.extui %x : i4 to i32
    %ye = arith.extsi %y : i8 to i32
    %m = arith.muli %xe, %ye : i32
    %s = arith.addi %acc, %m : i32
    linalg.yield %s : i32
  } -> tensor<2x2xi32>
  return %0 : tensor<2x2xi32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %generic = transform.structured.match ops{["linalg.generic"]} in %root : (!transform.any_op) -> !transform.any_op
    %func = transform.get_parent_op %generic <isolated_from_above> : (!transform.any_op) -> !transform.any_op
    %0 = transform.structured.vectorize_children_and_apply_patterns %func : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
```

Command:
```console
$ mlir-opt matmul.mlir -transform-interpreter -test-transform-dialect-erase-schedule --convert-vector-to-llvm='enable-arm-neon enable-arm-i8mm'
```

I ran the commands shown here and below on the commit above.

## Expected behaviour

The `i4` operand is zero-extended to `i8`, as in the source. The comment of the pattern says that it handles extensions "from iN (N <= 8) to i32" and that "all four signed/unsigned combinations for input operands are supported".

## Actual behaviour

It is sign-extended (excerpt of the output):

```mlir
    %12 = arith.extsi %7 : vector<2x8xi4> to vector<2x8xi8>
    %32 = arm_neon.intr.usmmla %31, %19, %25 : vector<16xi8> to vector<4xi32>
```

`usmmla` then takes the byte as unsigned, so 15 becomes 255.

I ran the contraction alone, with all elements of one row of each operand set to the values below and an accumulator of 0. Each result is a sum of eight equal products:

| lhs | rhs | right | with `enable-arm-neon enable-arm-i8mm` | without the options |
|---|---|---|---|---|
| unsigned `i4`, 15 | signed `i8`, 1 | 120 | **2040** | 120 |
| unsigned `i8`, 1 | signed `i4`, −1 | −8 | **120** | −8 |
| unsigned `i4`, 15 | signed `i4`, −1 | −120 | **30600** | −120 |
| signed `i4`, −1 | unsigned `i8`, 1 | −8 | **120** | −8 |
| signed `i8`, 1 | unsigned `i4`, 15 | 120 | **2040** | 120 |
| signed `i4`, −1 | unsigned `i4`, 15 | −120 | **30600** | −120 |
| unsigned `i8`, 255 | signed `i8`, 1 | 2040 | 2040 | 2040 |
| signed `i8`, 1 | signed `i4`, −1 | −8 | −8 | −8 |

<details>
<summary>How it was run</summary>

The function, here for the first row:

```mlir
func.func @vector_arm_neon_unsigned_signed(%lhs: vector<2x8xi4>, %rhs: vector<2x8xi8>, %acc : vector<2x2xi32>) -> vector<2x2xi32> {
  %lhs_extsi = arith.extui %lhs : vector<2x8xi4> to vector<2x8xi32>
  %rhs_extsi = arith.extsi %rhs : vector<2x8xi8> to vector<2x8xi32>
  %res = vector.contract {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %lhs_extsi, %rhs_extsi, %acc : vector<2x8xi32>, vector<2x8xi32> into vector<2x2xi32>
  return %res : vector<2x2xi32>
}
```

A second function calls it with constants and stores the result. Both were lowered with `mlir-opt --lower-vector-multi-reduction --convert-vector-to-llvm='enable-arm-neon enable-arm-i8mm' --convert-func-to-llvm --convert-arith-to-llvm --convert-ub-to-llvm --reconcile-unrealized-casts | mlir-translate --mlir-to-llvmir` and compiled with `clang --target=aarch64-linux-gnu -march=armv8.2-a+i8mm -O0` (clang 18 does not know the attribute `nocreateundeforpoison`; I removed it). The binary contains one `usmmla`.

</details>

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `LowerContractToNeonPatterns`, `usmmla vector.contract`, `enable-arm-i8mm`, `ArmNeon usmmla i4 sign extension` on 2026-12-23; no report of this bug found.
- #255127 (open), which I also reported, is another bug in the same pattern: it does not check the indexing maps and the combining kind.
- PR #144698 (merged) added the mixed-sign case. Its tests use `i8` operands for it, which need no extension; the tests with `i4` have two signed operands.

## AI Declaration

This bug was found by reading the code, at a place that an AI step of my automated MLIR testing tool had pointed to; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`usmmla` takes the first operand as unsigned and the second one as signed. If the lhs is signed and the rhs unsigned, the pattern sets `swapOperands`. So in the mixed case the lhs is signed exactly when `swapOperands` is true. The two conditions have it the other way round:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/ArmNeon/Transforms/LowerContractToNeonPatterns.cpp#L379-L397

**Possible fix direction:**

Exchange `!swapOperands` and `swapOperands` in the two conditions. As a local experiment I did that. The four inputs with one `i4` operand then get the right extensions, and the tests in `Dialect/ArmNeon` and `Conversion/VectorToLLVM` still pass.

</details>
