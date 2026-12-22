> Draft, not filed. I do not plan to file it unless someone asks.

# [fuzzer-found][mlir][vector] vector.shape_cast, vector.to_elements and vector.from_elements assert in getNumElements when a vector type has more than INT64_MAX elements

## LLVM version and environment

- Commit: `f4f536f5fc51d874a6815f5817f2976296295aaa` (2026-12-20)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

**About the input:** the sizes are only written in the vector types, and they are unrealistically large (2^64 and
(2^63 − 1)^2 elements). Such types are accepted on their own: `VectorType::verify` only requires each dimension to be
positive, so a function that just passes such a vector through verifies (`type-only.mlir` below). No pass is run.

`shape-cast.mlir`:
```mlir
func.func @f(%v: vector<4294967296x4294967296xf32>) -> vector<1xf32> {
  %0 = vector.shape_cast %v : vector<4294967296x4294967296xf32> to vector<1xf32>
  return %0 : vector<1xf32>
}
```

`to-elements.mlir`:
```mlir
func.func @f(%v: vector<9223372036854775807x9223372036854775807xf32>) -> f32 {
  %0 = vector.to_elements %v : vector<9223372036854775807x9223372036854775807xf32>
  return %0 : f32
}
```

`to-elements.generic.mlir` (the same op in generic form, so that the parser does not infer the result types):
```mlir
"func.func"() <{function_type = (vector<9223372036854775807x9223372036854775807xf32>) -> f32, sym_name = "f"}> ({
^bb0(%arg0: vector<9223372036854775807x9223372036854775807xf32>):
  %0 = "vector.to_elements"(%arg0) : (vector<9223372036854775807x9223372036854775807xf32>) -> f32
  "func.return"(%0) : (f32) -> ()
}) : () -> ()
```

`from-elements.mlir`:
```mlir
func.func @f(%a: f32) -> vector<9223372036854775807x9223372036854775807xf32> {
  %0 = vector.from_elements %a : vector<9223372036854775807x9223372036854775807xf32>
  return %0 : vector<9223372036854775807x9223372036854775807xf32>
}
```

`type-only.mlir`:
```mlir
func.func @f(%v: vector<4294967296x4294967296xf32>) -> vector<4294967296x4294967296xf32> {
  return %v : vector<4294967296x4294967296xf32>
}
```

Commands:
```console
$ mlir-opt shape-cast.mlir
$ mlir-opt to-elements.mlir
$ mlir-opt to-elements.generic.mlir
$ mlir-opt from-elements.mlir
$ mlir-opt type-only.mlir -o /dev/null && echo verifies
```

I ran these commands on the commit above.

## Expected behaviour

A diagnostic instead of an assertion, as the `tensor.collapse_shape`/`expand_shape` verifier now reports
`number of elements exceeds the int64 range` (PR #222117); or, alternatively, `VectorType::verify` rejecting vector
types whose element count does not fit in `int64_t`.

## Actual behaviour

```console
$ mlir-opt shape-cast.mlir
mlir-opt: .../mlir/lib/IR/BuiltinTypeInterfaces.cpp:86: static int64_t mlir::ShapedType::getNumElements(ArrayRef<int64_t>): Assertion `num.has_value() && "integer overflow in element count computation"' failed.
...
#12 ... mlir::vector::ShapeCastOp::verify() VectorOps.cpp:7010:36
...
#19 ... (anonymous namespace)::OperationVerifier::verifyOnEntrance(mlir::Operation&) Verifier.cpp:315:25
$ mlir-opt to-elements.mlir
mlir-opt: .../mlir/lib/IR/BuiltinTypeInterfaces.cpp:86: static int64_t mlir::ShapedType::getNumElements(ArrayRef<int64_t>): Assertion `num.has_value() && "integer overflow in element count computation"' failed.
...
#16 ... mlir::vector::ToElementsOp::inferReturnTypes(mlir::MLIRContext*, std::optional<mlir::Location>, mlir::vector::ToElementsOpAdaptor, llvm::SmallVectorImpl<mlir::Type>&) VectorOps.cpp:2821:23
...
#19 ... mlir::vector::ToElementsOp::parse(mlir::OpAsmParser&, mlir::OperationState&) VectorOps.cpp.inc:15831:7
$ mlir-opt to-elements.generic.mlir
mlir-opt: .../mlir/lib/IR/BuiltinTypeInterfaces.cpp:86: static int64_t mlir::ShapedType::getNumElements(ArrayRef<int64_t>): Assertion `num.has_value() && "integer overflow in element count computation"' failed.
...
#12 ... mlir::ShapedType::getNumElements() const BuiltinTypeInterfaces.h.inc:639:14
#13 ... mlir::vector::ToElementsOp::verifyInvariantsImpl() VectorOps.cpp.inc:15793:88
$ mlir-opt from-elements.mlir
mlir-opt: .../mlir/lib/IR/BuiltinTypeInterfaces.cpp:86: static int64_t mlir::ShapedType::getNumElements(ArrayRef<int64_t>): Assertion `num.has_value() && "integer overflow in element count computation"' failed.
...
#13 ... mlir::vector::FromElementsOp::parse(mlir::OpAsmParser&, mlir::OperationState&) VectorOps.cpp.inc:5509:131
$ mlir-opt type-only.mlir -o /dev/null && echo verifies
verifies
```

**Without assertions.** `ShapedType::getNumElements` multiplies without a check when `NDEBUG` is defined, so the
counts wrap. I have no full release build. On a mixed build (an assertions build of llvm-project `a3d2ef164f1e` in which
only `BuiltinTypeInterfaces.cpp` was recompiled with `NDEBUG`, so that `getNumElements` is the unchecked loop; its
disassembly is a chain of `imul`s), the same kind of inputs are accepted when the wrapped count matches:

- `vector.shape_cast` from `vector<9223372036854775807x9223372036854775807xf32>` to `vector<1xf32>` verifies, because
  (2^63 − 1)^2 is 1 modulo 2^64; to `vector<2xf32>` it is rejected with
  `has different number of elements at source (1) and result (2)`.
- `vector.to_elements` of that type with one result (custom and generic form), and `vector.from_elements` with one
  operand, verify. With two they are rejected; for `from_elements` the message is
  `number of operands and types do not match: got 2 operands and 1 types`.

This is not a release build: only that one file is compiled without assertions. Signed overflow is undefined
behaviour in C++; the wrap-around is what clang -O2 produced there. These runs are from 2026-12-19; the functions
involved are the same on the commit above, and I did not rebuild the mixed build for it.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: Searched open and closed `llvm/llvm-project` issues and PRs for `vector.shape_cast overflow`, `ShapeCastOp verify`, `"integer overflow in element count computation"`, `tryGetNumElements`, `getNumElements overflow`, `element count overflow`, `vector.to_elements overflow`, `vector.from_elements overflow`, `ShapedTypeMatchesElementCountAndTypes` and `ToElementsOp inferReturnTypes` on 2026-12-20; no report about these ops.
- The same assertion, fixed elsewhere: #221590 / PR #222117 (tensor reshape verifiers), #178362 / PR #178395 (added `tryGetNumElements` and this assertion), #202529 and #204297 / PR #205245 (mem2reg), #64638 / PR #186276 (promote-buffers-to-stack).

## AI Declaration

This testcase was generated by an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

With assertions, `ShapedType::getNumElements` asserts on overflow; without them it is a plain product:

https://github.com/llvm/llvm-project/blob/f4f536f5fc51d874a6815f5817f2976296295aaa/mlir/lib/IR/BuiltinTypeInterfaces.cpp#L83-L93

`vector.shape_cast` compares the two counts:

https://github.com/llvm/llvm-project/blob/f4f536f5fc51d874a6815f5817f2976296295aaa/mlir/lib/Dialect/Vector/IR/VectorOps.cpp#L7009-L7016

`vector.to_elements` and `vector.from_elements` (the only users of this constraint) check the count through the ODS
constraint `ShapedTypeMatchesElementCountAndTypes`, which calls `getNumElements` through `ElementCount`:

https://github.com/llvm/llvm-project/blob/f4f536f5fc51d874a6815f5817f2976296295aaa/mlir/include/mlir/IR/OpBase.td#L534-L536

https://github.com/llvm/llvm-project/blob/f4f536f5fc51d874a6815f5817f2976296295aaa/mlir/include/mlir/IR/OpBase.td#L645-L653

When parsing the custom form, `from_elements` gets its operand types from code that `mlir-tblgen` generates for this
constraint (`SmallVector<Type>(getNumElements(), elementType)`):

https://github.com/llvm/llvm-project/blob/f4f536f5fc51d874a6815f5817f2976296295aaa/mlir/tools/mlir-tblgen/OpFormatGen.cpp#L4186-L4192

and `to_elements` infers its result types in `ToElementsOp::inferReturnTypes`:

https://github.com/llvm/llvm-project/blob/f4f536f5fc51d874a6815f5817f2976296295aaa/mlir/lib/Dialect/Vector/IR/VectorOps.cpp#L2815-L2823

**Possible fix direction (hypothesis):**

Follow PR #222117: use `ShapedType::tryGetNumElements()` and emit an error when the count does not fit, in
`ShapeCastOp::verify`, in the `ElementCount`/`ShapedTypeMatchesElementCountAndTypes` predicate (which covers both ops'
verifiers), in the `OpFormatGen` code above, and in `ToElementsOp::inferReturnTypes`. Alternatively, reject such types
in `VectorType::verify`, which would also cover other users of `getNumElements` on vectors.

</details>
