> Draft, not filed. I do not plan to file it unless someone asks. F369.
> Lower because I found no example that passes a vector `shape.shape_of` or `shape.dim` to this canonicalization: none is in the tests and sources of MLIR, IREE, StableHLO, torch-mlir, onnx-mlir and Triton. `--convert-shape-to-std` fails on the second function of the reproducer. The wrong value was read from the output of the pass, not observed on a machine with scalable vectors.

# [fuzzer-found][mlir][shape] canonicalize folds shape.shape_of and shape.dim of a scalable vector to its minimum size

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`repro.mlir`:
```mlir
func.func @shape_of_static_with_shape_result(%arg0: vector<[4]xf32>) -> !shape.shape {
  %0 = shape.shape_of %arg0 : vector<[4]xf32> -> !shape.shape
  return %0 : !shape.shape
}

func.func @extent(%arg0: vector<[4]xf32>) -> index {
  %c0 = arith.constant 0 : index
  %shape = shape.shape_of %arg0 : vector<[4]xf32> -> tensor<1xindex>
  %n = tensor.extract %shape[%c0] : tensor<1xindex>
  return %n : index
}

func.func @dim(%arg0: vector<[4]xf32>) -> index {
  %c0 = arith.constant 0 : index
  %n = shape.dim %arg0, %c0 : vector<[4]xf32>, index -> index
  return %n : index
}
```

Command:
```console
$ mlir-opt repro.mlir --canonicalize
```

The first function is `@shape_of_static_with_shape_result` of `mlir/test/Dialect/Shape/canonicalize.mlir`; I only changed `tensor<3xf32>` to `vector<[4]xf32>`. I ran the command on the commit above.

## Expected behaviour

`vector<[4]xf32>` has 4 * vscale elements, so none of the results is a constant.

## Actual behaviour

All three functions return the size for vscale = 1:

```mlir
  func.func @shape_of_static_with_shape_result(%arg0: vector<[4]xf32>) -> !shape.shape {
    %0 = shape.const_shape [4] : !shape.shape
    return %0 : !shape.shape
  }
  func.func @extent(%arg0: vector<[4]xf32>) -> index {
    %c4 = arith.constant 4 : index
    return %c4 : index
  }
  func.func @dim(%arg0: vector<[4]xf32>) -> index {
    %c4 = arith.constant 4 : index
    return %c4 : index
  }
```

With vscale = 2 the vector has 8 elements.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ShapeOfOpToConstShapeOp`, `shape.shape_of scalable vector`, `shape_of vector canonicalize`, `shape.shape_of vector`, `shape.shape_of canonicalize wrong`, `shape.dim scalable vector`, `shape.dim canonicalize vector`, `shape::DimOp fold` on 2026-12-25; no report of this bug found.
- Same class: PR #252085 added a check for scalable dimensions to the `transpose(broadcast)` fold.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`ShapeOfOpToConstShapeOp` matches any `ShapedType` with a static shape, and writes `getShape()` into the constant:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Shape/IR/Shape.cpp#L1713-L1726

`hasStaticShape()` only asks whether a dimension is dynamic. A scalable dimension is stored with its minimum size and a separate flag, so it counts as static.

`DimOp::fold` returns `getDimSize()` in the same way:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Shape/IR/Shape.cpp#L1100-L1114

**Possible fix direction (hypothesis):**

Do not fold scalable dimensions in either place. If `shape.shape_of` is not meant to take them, its verifier could reject them instead.

</details>
