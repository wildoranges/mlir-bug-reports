> **Draft note (delete before filing).** F172, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> Already in this repository as F172 (broadcast only); the extract pattern and the ArmSME tile input are new. Same class as F009, which was filed and fixed within six days. The upstream test uses a dynamic slice index; index 0 is my change. The third pattern (`FromElementsToShapeCast`) was added on 2026-12-22; the same pattern has another bug, F275. The fourth (`foldExtractFromShapeCastToShapeCast`) was added on 2026-12-29: `--arm-sve-legalize-vector-storage` writes the `vector.shape_cast` that it goes wrong on.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][vector] ExtractToShapeCast, BroadcastToShapeCast, FromElementsToShapeCast and foldExtractFromShapeCastToShapeCast ignore scalable dimensions (invalid vector.shape_cast in --canonicalize)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`tile.mlir` takes the first slice of the 128-bit ArmSME tile type:
```mlir
func.func @first_slice(%tile: vector<[1]x[1]xi128>) -> vector<[1]xi128> {
  %slice = vector.extract %tile[0] : vector<[1]xi128> from vector<[1]x[1]xi128>
  return %slice : vector<[1]xi128>
}
```

`broadcast.mlir`:
```mlir
func.func @f(%a: vector<4xf32>) -> vector<[1]x4xf32> {
  %0 = vector.broadcast %a : vector<4xf32> to vector<[1]x4xf32>
  return %0 : vector<[1]x4xf32>
}
```

`from-elements.mlir`:
```mlir
func.func @f(%a: vector<2x[3]xi8>) -> vector<3xi8> {
  %0 = vector.extract %a[0, 0] : i8 from vector<2x[3]xi8>
  %1 = vector.extract %a[0, 1] : i8 from vector<2x[3]xi8>
  %2 = vector.extract %a[0, 2] : i8 from vector<2x[3]xi8>
  %3 = vector.from_elements %0, %1, %2 : vector<3xi8>
  return %3 : vector<3xi8>
}
```

`chain.mlir`:
```mlir
func.func @extract_shapecast_dyn(%arg0: vector<[4]xf32>, %i: index) -> vector<2x2xf32> {
  %0 = vector.shape_cast %arg0 : vector<[4]xf32> to vector<[1]x2x2xf32>
  %1 = vector.extract %0[%i] : vector<2x2xf32> from vector<[1]x2x2xf32>
  return %1 : vector<2x2xf32>
}
```

`read.mlir`:
```mlir
func.func @arm_sve_3d(%mem: memref<?x2x2xf32>, %c0: index, %i: index) -> vector<2x2xf32> {
  %pad = arith.constant 0.0 : f32
  %v = vector.transfer_read %mem[%c0, %c0, %c0], %pad {in_bounds = [true, true, true]} : memref<?x2x2xf32>, vector<[1]x2x2xf32>
  %e = vector.extract %v[%i] : vector<2x2xf32> from vector<[1]x2x2xf32>
  return %e : vector<2x2xf32>
}
```

Commands:
```console
$ mlir-opt tile.mlir --canonicalize
$ mlir-opt broadcast.mlir --canonicalize
$ mlir-opt from-elements.mlir --canonicalize
$ mlir-opt chain.mlir --canonicalize
$ mlir-opt read.mlir --arm-sve-legalize-vector-storage --canonicalize
```

`vector<[1]x[1]xi128>` is the type of an ArmSME `.q` tile. `mlir/test/Conversion/VectorToArmSME/vector-to-arm-sme.mlir` has the same `vector.extract` with a dynamic slice index. `from-elements.mlir` is `@suffix_with_excess_zeros` of `mlir/test/Dialect/Vector/canonicalize/vector-from-elements.mlir`, with `[3]` instead of `3` in the source. `--arm-sve-legalize-vector-storage` turns the read in `read.mlir` into a 1-D read and the `vector.shape_cast` of `chain.mlir`; it succeeds on its own.

I ran the commands shown here and below on the commit above.

## Expected behaviour

`--canonicalize` should leave these ops alone, as it does for other ops that change the number of elements.

## Actual behaviour

```console
$ mlir-opt tile.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt tile.mlir --canonicalize
tile.mlir:2:12: error: 'vector.shape_cast' op has different number of scalable dims at source (2) and result (1)
$ mlir-opt broadcast.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt broadcast.mlir --canonicalize
broadcast.mlir:2:8: error: 'vector.shape_cast' op has different number of scalable dims at source (0) and result (1)
$ mlir-opt from-elements.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt from-elements.mlir --canonicalize
from-elements.mlir:5:8: error: 'vector.shape_cast' op has different number of scalable dims at source (1) and result (0)
$ mlir-opt chain.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt chain.mlir --canonicalize
chain.mlir:3:8: error: 'vector.shape_cast' op has different number of scalable dims at source (1) and result (0)
$ mlir-opt read.mlir -o /dev/null && echo verifies
verifies
$ mlir-opt read.mlir --arm-sve-legalize-vector-storage --canonicalize
read.mlir:4:8: error: 'vector.shape_cast' op has different number of scalable dims at source (1) and result (0)
```

With `1` instead of `[1]`, the first two canonicalize to a valid `vector.shape_cast`. With `3` instead of `[3]`, the third becomes `vector.extract %a[0]`. If the dimension that `chain.mlir` takes away is a fixed 1 (`vector<[4]xf32>` to `vector<1x2x[2]xf32>`), the result is a valid `vector.shape_cast`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `ExtractToShapeCast`, `BroadcastToShapeCast`, `FromElementsToShapeCast`, `vector.shape_cast scalable canonicalize`, `"different number of scalable dims"`, `vector.broadcast scalable shape_cast canonicalize` on 2026-12-22, and for `foldExtractFromShapeCastToShapeCast` and `"different number of scalable dims" shape_cast` on 2026-12-29; no report of this bug found.
- Same class: #251394 (`transpose(broadcast)` fold, fixed by PR #252085).

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The first two patterns decide with `getNumElements()`, which counts `[1]` as 1:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/IR/VectorOps.cpp#L2620-L2645

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/IR/VectorOps.cpp#L3394-L3416

The third one multiplies `getDimSize()` of the trailing source dimensions, which is 3 for `[3]`:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/IR/VectorOps.cpp#L3082-L3093

The fourth compares `getNumElements()` of the source of the cast and of the extracted vector:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/Vector/IR/VectorOps.cpp#L2544-L2563

`ShapeCastOp::verify` requires the same number of scalable dimensions on both sides. The first two patterns were added by PR #174452, the third by PR #139819.

**Possible fix direction:**

Also compare the number of scalable dimensions before rewriting (hypothesis for the first two and the fourth). The result of `vector.from_elements` is never scalable, so the third pattern can reject a scalable source. As a local experiment I did that: `from-elements.mlir` is then unchanged, and the tests in `Dialect/Vector` still pass.

</details>
