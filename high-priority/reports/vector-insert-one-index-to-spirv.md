> **Draft, not filed.** F366, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High because an upstream pass writes the input: `lower-vector-multi-reduction` makes this insert out of a `vector.multi_reduction` on `index` (shown below), and the next pass fails on it.
> Against it: I ran the two passes one after the other by hand and found no pipeline that does. The insert needs `lowering-strategy=inner-reduction`, which is not the default, and one `--canonicalize` between the two passes turns it into a `vector.broadcast`, which converts. IREE's SPIR-V pipeline uses the default strategy and runs the canonicalizer before the conversion. The input is hand-written. Nothing was found that writes the 0-D case, which asserts. It is one of the weaker entries of the list; with these points it could also go on the mid-priority list.

# [fuzzer-found][mlir][SPIR-V][vector] convert-vector-to-spirv fails on vector.insert of an index into a one-element vector (invalid spirv.CompositeInsert; assertion for vector<index>)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`insert.mlir`:
```mlir
func.func @insert_size1_vector(%arg0 : vector<1xindex>, %arg1: index) -> vector<1xindex> {
  %1 = vector.insert %arg1, %arg0[0] : index into vector<1xindex>
  return %1 : vector<1xindex>
}
```

`insert-0d.mlir`:
```mlir
func.func @insert_0d_vector(%arg0 : vector<index>, %arg1: index) -> vector<index> {
  %1 = vector.insert %arg1, %arg0[] : index into vector<index>
  return %1 : vector<index>
}
```

Commands:
```console
$ mlir-opt insert.mlir --convert-vector-to-spirv
$ mlir-opt insert-0d.mlir --convert-vector-to-spirv
```

`insert.mlir` is `@insert_size1_vector` of `mlir/test/Conversion/VectorToSPIRV/vector-to-spirv.mlir` with `index` instead of `f32`.

`lower-vector-multi-reduction` writes such an insert when its strategy is `inner-reduction`. `reduce.mlir` sums each row of a 1x4 vector of indices:
```mlir
func.func @sum(%v: vector<1x4xindex>, %acc: vector<1xindex>) -> vector<1xindex> {
  %0 = vector.multi_reduction <add>, %v, %acc [1] : vector<1x4xindex> to vector<1xindex>
  return %0 : vector<1xindex>
}
```

```console
$ mlir-opt reduce.mlir -lower-vector-multi-reduction=lowering-strategy=inner-reduction -convert-vector-to-spirv
```

I ran the commands on the commit above.

## Expected behaviour

The result is the inserted value, as it is for `f32`, with one element and in 0-D. `index` vectors with more elements are converted: `@insert_index_vector` in the same test file inserts into `vector<4xindex>`.

## Actual behaviour

The first command fails:

```
insert.mlir:2:8: error: 'spirv.CompositeInsert' op operand #1 must be vector of bool or 8/16/32/64-bit integer or ...
insert.mlir:2:8: note: see current operation: %2 = "spirv.CompositeInsert"(%1, %0) <{indices = [0 : i32]}> : (i32, i32) -> i32
```

The second one asserts:

```
llvm/include/llvm/ADT/SmallVector.h:309: reference llvm::SmallVectorTemplateCommon<mlir::OpFoldResult>::operator[](size_type) [T = mlir::OpFoldResult]: Assertion `idx < size()' failed.
```

The third one fails like the first, on

```mlir
    %3 = vector.insert %2, %cst [0] : index into vector<1xindex>
```

With `i32` instead of `index`, it succeeds. It also does with the default strategy (`inner-parallel`), which makes no insert, and with `-canonicalize` before `-convert-vector-to-spirv`, which turns the insert into a `vector.broadcast`. Vectorizing a `linalg.reduce` on `index` gives the same reduction and the same error.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `VectorInsertOpConvert`, `vector.insert index spirv CompositeInsert`, `convert-vector-to-spirv vector<1xindex>`, `convert-vector-to-spirv vector.insert`, `convert-vector-to-spirv crash`, `spirv.CompositeInsert single element vector` on 2026-12-25; no report of this bug found.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`VectorInsertOpConvert` has a special case for one-element vectors, but its condition is `isIntOrFloat()`, which is false for `index`:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/VectorToSPIRV/VectorToSPIRV.cpp#L336-L350

The type converter maps `index` to `i32` and one-element vectors to scalars, so the destination is an `i32` at this point. The pattern goes on and creates `spirv.CompositeInsert` into a scalar, or, for a 0-D vector, reads the first element of an empty list of positions.

`VectorExtractOpConvert` in the same file checks whether the converted source is a scalar, and handles `index`.

The insert in `reduce.mlir` comes from here:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/Transforms/LowerVectorMultiReduction.cpp#L437-L438

**Possible fix direction (not tried):**

Use `isIntOrIndexOrFloat()`, or check whether the converted destination is a scalar as `VectorExtractOpConvert` does.

</details>
