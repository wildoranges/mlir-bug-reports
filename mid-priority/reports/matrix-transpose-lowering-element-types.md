> **Draft note (delete before filing).** Draft, not filed. F444, mid priority. Not filed. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: `convert-vector-to-llvm` is in many pipelines, the Linalg vectorizer writes transposes of `index` vectors, and an unmodified upstream test shows the bug. But it needs the option `vector-transpose-lowering=llvmintr`, which is not the default, and I found no pipeline that sets it. That decides the tier.
> [F443](../../lower-priority/reports/matrix-multiply-lowering-float-types.md) (lower priority) is the same omission in the lowering to `llvm.intr.matrix.multiply`. It needs a change of its own.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][vector] convert-vector-to-llvm with vector-transpose-lowering=llvmintr creates an invalid llvm.intr.matrix.transpose for index, f8 and pointer elements

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`transpose.mlir`:
```mlir
func.func @transpose(%arg0: vector<2x4xindex>) -> vector<4x2xindex> {
  %0 = vector.transpose %arg0, [1, 0] : vector<2x4xindex> to vector<4x2xindex>
  return %0 : vector<4x2xindex>
}
```

Command:
```console
$ mlir-opt transpose.mlir --convert-vector-to-llvm=vector-transpose-lowering=llvmintr
```

This is `@transpose` of `mlir/test/Dialect/Vector/vector-transpose-to-matrix-intrinsics-transform.mlir`. I only changed the element type from `f32` to `index`. With `f8E4M3FN` it is the same. I ran the commands on the commit above.

An unmodified upstream test gives this error, too. The test itself uses the default lowering:

```console
$ mlir-opt mlir/test/Integration/Dialect/Vector/CPU/index-vectors.mlir --convert-vector-to-llvm=vector-transpose-lowering=llvmintr
```

## Expected behaviour

The transpose is lowered, as it is with the three other values of the option: `eltwise` (the default), `shuffle1d` and `shuffle16x16` accept the `index` and the `f8E4M3FN` input. With `i64` elements, `llvmintr` works.

## Actual behaviour

```
transpose.mlir:2:8: error: 'llvm.intr.matrix.transpose' op operand #0 must be LLVM dialect-compatible fixed-length vector type, but got 'vector<8xindex>'
```

With `--verify-each=false` the pass succeeds and leaves the invalid op in its output.

With pointer elements the pass succeeds, and LLVM rejects the intrinsic later. `transpose-ptr.mlir`:
```mlir
func.func @transpose(%arg0: vector<1x4x!llvm.ptr>) -> vector<4x1x!llvm.ptr> {
  %0 = vector.transpose %arg0, [1, 0] : vector<1x4x!llvm.ptr> to vector<4x1x!llvm.ptr>
  return %0 : vector<4x1x!llvm.ptr>
}
```

```console
$ mlir-opt transpose-ptr.mlir --convert-vector-to-llvm=vector-transpose-lowering=llvmintr --convert-ub-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts -o ptr.mlir
$ mlir-translate --mlir-to-llvmir ptr.mlir -o /dev/null
Result type must be an integer or floating-point type!
ptr @llvm.matrix.transpose.v4p0
```

With `eltwise` both commands succeed.

Transposes of `index` vectors come from the Linalg vectorizer: a `linalg.generic` that yields `linalg.index 0` in a 4x8 iteration space becomes, with `transform.structured.vectorize_children_and_apply_patterns`,

```mlir
%1 = vector.transpose %0, [1, 0] : vector<8x4xindex> to vector<4x8xindex>
```

After bufferization, `convert-vector-to-llvm=vector-transpose-lowering=llvmintr` gives the error above for it (`vector<32xindex>`), and the default lowering works. `mlir/test/Dialect/Linalg/vectorization/extract-with-patterns.mlir` checks for such transposes, too.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `TransposeOpToMatrixTransposeOpLowering`, `llvm.intr.matrix.transpose index`, `vector.transpose llvmintr`, `vector.flat_transpose index`, `VectorFlatTransposeOpConversion`, `populateVectorTransposeToFlatTranspose`, `"must be LLVM dialect-compatible vector type, but got"` on 2026-12-28; no report of this bug found.
- PR #144307 (merged 2025-07-21) removed the conversion that changed the element type; see the analysis.
- PR #253639 (merged 2026-12-18) added a verifier for the shapes of `llvm.intr.matrix.transpose`. It does not touch this pattern.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`TransposeOpToMatrixTransposeOpLowering` checks scalability, the rank and the permutation, but not the element type. It creates the LLVM dialect op on the original element type:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/VectorToLLVM/ConvertVectorToLLVM.cpp#L2298-L2318

The pattern runs in the greedy rewrite at the start of the pass, before the dialect conversion. The type converter does not see the new op.

**From reading the history (I did not run the older version):**

Before #144307, the transpose went through `vector.flat_transpose`, whose definition listed `Index` as an element type. `VectorFlatTransposeOpConversion` lowered it with `typeConverter->convertType` and the converted operand. #144307 creates the LLVM dialect op directly, so the type conversion is gone.

**Possible fix direction (not tried):**

Convert the element type before the op is created. Or return failure when the element type is neither a signless integer nor a floating-point type of the LLVM dialect; the other transpose patterns of the pass can then take the op.

</details>
