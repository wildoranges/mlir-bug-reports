# [fuzzer-found][mlir][linalg] linalg vectorizer treats a trailing linalg.index in a reduction as already reduced (IREE returns wrong sums; otherwise invalid IR or an assertion)

## LLVM version and environment

- Commit: `4c1d8c919dca9542fa703245445f8c8523a44d61` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux
- IREE runs: `d7527a5cff72` (assertions on), whose bundled llvm-project (`d894eac409`) has the same code as the commit above

## Reproducer

A sum of `linalg.index` over the last dimension, compiled and run with IREE. `sum.mlir`:
```mlir
func.func @sum_of_index(%shape: tensor<4x16x8xi32>, %init: tensor<4x16xi32>) -> tensor<4x16xi32> {
  %0 = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%shape : tensor<4x16x8xi32>) outs(%init : tensor<4x16xi32>) {
  ^bb0(%in: i32, %acc: i32):
    %i = linalg.index 2 : index
    %v = arith.index_cast %i : index to i32
    %s = arith.addi %v, %acc : i32
    linalg.yield %s : i32
  } -> tensor<4x16xi32>
  return %0 : tensor<4x16xi32>
}
```

The same bug upstream, without IREE. `silent.mlir` (the index of a dimension that is not reduced, and an accumulator that happens to have the same vector shape):
```mlir
func.func @sum_index(%input: tensor<4x16x8xindex>, %output: tensor<8xindex>)
  -> tensor<8xindex>
{
  %0 = linalg.generic {
      indexing_maps = [
        affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
        affine_map<(d0, d1, d2) -> (d2)>
      ],
      iterator_types = ["reduction", "reduction", "parallel"]
    } ins(%input : tensor<4x16x8xindex>) outs(%output : tensor<8xindex>) {
    ^bb0(%arg0: index, %arg1: index):
      %1 = linalg.index 2 : index
      %2 = arith.addi %1, %arg1 : index
      linalg.yield %2 : index
    } -> tensor<8xindex>
  return %0 : tensor<8xindex>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %3 = transform.structured.match ops{["linalg.generic"]} in %arg1 : (!transform.any_op) -> !transform.any_op
    %4 = transform.get_parent_op %3 <isolated_from_above> : (!transform.any_op) -> !transform.any_op
    %5 = transform.structured.vectorize_children_and_apply_patterns %4 : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
```

`invalid.mlir` is the same function with `iterator_types = ["parallel", "parallel", "reduction"]`, an accumulator of type `tensor<4x16xindex>` and the map `(d0, d1, d2) -> (d0, d1)` for it.

I ran the commands shown here and below on the commit above.

## Expected behaviour

Every element of the result of `sum.mlir` should be 0 + 1 + ... + 7 = 28. `silent.mlir` with an accumulator of 100 should give `100 + 4 * 16 * j` for element `j`. `invalid.mlir` should vectorize to valid IR.

## Actual behaviour

IREE's CPU backend returns 4, 6, 8, 10 instead of 28. Its VMVX backend, on the same program, returns 28:

```console
$ iree-compile --output-format=vm-bytecode --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=generic sum.mlir -o sum.vmfb
$ iree-run-module --device=local-task --module=sum.vmfb --function=sum_of_index --input=4x16x8xi32=0 --input=4x16xi32=0
EXEC @sum_of_index
result[0]: hal.buffer_view
4x16xi32=[4 6 8 10 4 6 8 10 4 6 8 10 4 6 8 10][4 6 8 10 4 6 8 10 4 6 8 10 4 6 8 10][4 6 8 10 4 6 8 10 4 6 8 10 ...
$ iree-compile --output-format=vm-bytecode --iree-hal-target-backends=vmvx sum.mlir -o sum.vmfb
$ iree-run-module --device=local-task --module=sum.vmfb --function=sum_of_index --input=4x16x8xi32=0 --input=4x16xi32=0
EXEC @sum_of_index
result[0]: hal.buffer_view
4x16xi32=[28 28 28 28 28 28 28 28 28 28 28 28 28 28 28 28][28 28 28 28 28 28 28 28 28 28 28 28 28 28 28 28][28 ...
```

IREE tiles the loop to 4x4, so the index vector and the accumulator are both `vector<4xi32>`, and the vectorizer adds them element by element: 0+4, 1+5, 2+6, 3+7.

`silent.mlir`, run once without and once with vectorization. `main.mlir` calls the function with an accumulator filled with 100 and prints the result:

```console
$ cat silent.mlir main.mlir | mlir-opt -test-transform-dialect-erase-schedule -one-shot-bufferize=bufferize-function-boundaries -convert-linalg-to-loops -lower-vector-multi-reduction -convert-vector-to-scf -test-lower-to-llvm | mlir-runner -e main -entry-point-result=void -shared-libs=lib/libmlir_runner_utils.so,lib/libmlir_c_runner_utils.so
# (excerpt of the output)
[100,  164,  228,  292,  356,  420,  484,  548]
$ cat silent.mlir main.mlir | mlir-opt -transform-interpreter -test-transform-dialect-erase-schedule -one-shot-bufferize=bufferize-function-boundaries -convert-linalg-to-loops -lower-vector-multi-reduction -convert-vector-to-scf -test-lower-to-llvm | mlir-runner -e main -entry-point-result=void -shared-libs=lib/libmlir_runner_utils.so,lib/libmlir_c_runner_utils.so
# (excerpt of the output)
[100,  101,  102,  103,  104,  105,  106,  107]
```

The two reductions became one addition:

```console
$ mlir-opt silent.mlir -transform-interpreter
# (excerpt of the output)
    %2 = arith.addi %1, %cst : vector<8xindex>
```

When the shapes differ, the pass builds an invalid reduction, or asserts if the combiner is not a known reduction (`assert.mlir`: all iterators `parallel`, `arith.subi`):

```console
$ mlir-opt invalid.mlir -transform-interpreter
invalid.mlir:13:12: error: 'vector.multi_reduction' op reduction dimension out of range: 2
$ mlir-opt assert.mlir -transform-interpreter
mlir-opt: .../mlir/lib/Dialect/Linalg/Transforms/Vectorization.cpp:671: Operation *buildMultiDimReduce(OpBuilder &, Operation *, Value, Value, ArrayRef<bool>): Assertion `maybeKind && "Failed precondition: could not get reduction kind"' failed.
...
#17 ... buildMultiDimReduce(mlir::OpBuilder&, mlir::Operation*, mlir::Value, mlir::Value, llvm::ArrayRef<bool>) Vectorization.cpp:674:20
#18 ... reduceIfNeeded(mlir::OpBuilder&, mlir::linalg::LinalgOp, mlir::Operation*, mlir::Value, mlir::Value, mlir::IRMapping const&) Vectorization.cpp:1322:10
#19 ... vectorizeOneOp(mlir::RewriterBase&, VectorizationState&, mlir::linalg::LinalgOp, mlir::Operation*, mlir::IRMapping const&, llvm::ArrayRef<std::function<VectorizationHookResult (mlir::Operation*, mlir::IRMapping const&)> >) Vectorization.cpp:1388:9
#20 ... vectorizeAsLinalgGeneric(mlir::RewriterBase&, VectorizationState&, mlir::linalg::LinalgOp, llvm::SmallVectorImpl<mlir::Value>&) Vectorization.cpp:1563:9
```

Controls: `silent.mlir` with `linalg.index 0` and `sum.mlir` with `linalg.index 1` give the right results. So does `sum.mlir` when the body first adds the index to `%in` and then to the accumulator.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `vectorizeLinalgIndex`, `linalg.index vectorize reduction`, `reduceIfNeeded vectorization`, `linalg.index vectorization`, `vectorization multi_reduction out of range` on 2026-12-22; no report of this bug found.
- Related, different cause: #236866 (closed 2026-12-23; the combined value is a scalar defined outside the body) goes wrong in the same `reduceIfNeeded`. Its fix PRs #238302 (merged 2026-12-23) and #252000 (open) only broadcast scalars, so from reading them neither fixes the index case. #238302 also removes the "same shape" shortcut, so `silent.mlir` would then probably fail like `invalid.mlir` instead of giving wrong values. I have not built either PR.

## AI Declaration

This testcase was generated by an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`vectorizeLinalgIndex` returns a one-dimensional vector for the last dimension and leaves the broadcast to a later step; for any other dimension it broadcasts to the full iteration space itself:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/Linalg/Transforms/Vectorization.cpp#L807-L818

Elementwise ops do that broadcast, but a combiner goes through `reduceIfNeeded` first, which looks only at the shapes. Equal shapes are taken for "already reduced"; different shapes give a `vector.multi_reduction` whose dimensions refer to the full iteration space:

https://github.com/llvm/llvm-project/blob/4c1d8c919dca9542fa703245445f8c8523a44d61/mlir/lib/Dialect/Linalg/Transforms/Vectorization.cpp#L1309-L1323

The controls with another dimension go through the broadcasting branch.

**Possible fix direction (hypothesis):**

Broadcast to the canonical vector shape for the last dimension too.

</details>
