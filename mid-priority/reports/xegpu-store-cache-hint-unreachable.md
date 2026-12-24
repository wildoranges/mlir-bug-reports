> **Draft note (delete before filing).** F283, mid priority. Not filed. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: the pipeline aborts at all three levels on an unmodified upstream test function, and the hints are those of the documentation of the op. But no code in the repository writes a cache hint on a store, and XeVM has no "cached" for writes, so the maintainers may prefer a stricter verifier.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][xegpu] convert-xegpu-to-xevm reaches llvm_unreachable for cache hints that the verifier and the documentation of xegpu.store allow (cached, and write_through for L3)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`cached.mlir`:
```mlir
gpu.module @m {
  gpu.func @store_scatter(%dest: memref<256xf16>) kernel attributes {known_block_size = array<i32: 256, 1, 1>} {
    %val = arith.constant dense<25.5> : vector<256xf16>
    %offset = arith.constant dense<0> : vector<256xindex>
    %mask = arith.constant dense<1> : vector<256xi1>
    xegpu.store %val, %dest[%offset], %mask <{l1_hint = #xegpu.cache_hint<cached>}>
      : vector<256xf16>, memref<256xf16>, vector<256xindex>, vector<256xi1>
    gpu.return
  }
}
```

`l3.mlir`:
```mlir
gpu.module @m {
  gpu.func @store_l3(%dest: i64, %val: vector<1xf32>, %offsets: vector<1xindex>, %mask: vector<1xi1>) {
    xegpu.store %val, %dest[%offsets], %mask <{l1_hint = #xegpu.cache_hint<uncached>,
                             l2_hint = #xegpu.cache_hint<write_back>,
                             l3_hint = #xegpu.cache_hint<write_through>}>
      : vector<1xf32>, i64, vector<1xindex>, vector<1xi1>
    gpu.return
  }
}
```

Commands:
```console
$ mlir-opt cached.mlir --convert-xegpu-to-xevm
$ mlir-opt l3.mlir --convert-xegpu-to-xevm
```

The first one is `@store_scatter` of `mlir/test/Dialect/XeGPU/propagate-layout-subgroup.mlir`, unmodified, in a `gpu.module` of its own. That test runs only the layout propagation. The second one has the hints of example 2 in the description of `xegpu.store`. I ran the commands on the commit above.

## Expected behaviour

The hints are lowered, or the pass reports that they are not supported.

## Actual behaviour

Both commands abort:

```
Unsupported cache control.
UNREACHABLE executed at mlir/lib/Conversion/XeGPUToXeVM/XeGPUToXeVM.cpp:209!
```

(Line 186 for the second one.) `--gpu-lower-to-xevm-pipeline` with `binary-format=skip` aborts on the first input as well, with `xegpu-op-level` set to `workgroup` (the default), `subgroup` or `lane`. With `write_back` in place of `cached` it is lowered, and so is an `xegpu.load` with `cached`.

These places allow the hints:

- `XeGPUAttrs.td` has the comment "valid for read and write" next to `cached`.
- The verifier (`isWriteHintOrNone` in `XeGPUOps.cpp`) accepts `cached`, `uncached`, `write_back` and `write_through` for writes.
- Example 1 of `xegpu.store` has `cached` for all three levels. Example 2, and both examples of `xegpu.store_nd`, have `l3_hint = write_through`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `Unsupported cache control`, `translateStoreXeGPUCacheHint`, `xegpu store cache_hint` on 2026-12-23; no report of this bug found.
- PR #190954 changed the default when a hint is missing in the same function.
- #180107 (fixed) was another `llvm_unreachable` in this pass, for an element type.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`translateStoreXeGPUCacheHint` has no case for `cached`, and for L3 it only knows `uncached` and `write_back`:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/XeGPUToXeVM/XeGPUToXeVM.cpp#L170-L211

Without assertions this is undefined behaviour.

**Possible fix direction:**

Either map these hints to a cache control of XeVM, or report an unsupported hint. XeVM has no "cached" for writes, so somebody who knows the hardware should decide. As a local experiment I returned failure from the function and reported it in its three callers. The commands then fail with "failed to legalize operation", and the tests in `Dialect/{Arith,Linalg,SparseTensor,Tensor,Tosa,XeGPU}` and `Conversion` still pass. If the verifier is made stricter instead, the examples in the description and some tests have to change.

</details>
