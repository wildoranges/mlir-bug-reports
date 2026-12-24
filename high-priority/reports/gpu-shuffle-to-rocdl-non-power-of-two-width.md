> **Draft note (delete before filing).** F290, high priority. Not filed. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High-priority condition 1: the complete `--gpu-lower-to-rocdl-pipeline` gives a wrong `gpu.all_reduce` for every workgroup of fewer than 32 work items whose size is not a power of two; condition 2 holds as well, because an unmodified upstream test gets wrong code.
> Against it: nothing was run on an AMD GPU. The numbers come from a script that interprets the lowered kernel, and this build has no AMDGPU target, so the pipeline was looked at up to `gpu-module-to-binary`. Say so when asked; someone with a GPU can check it with the first input.
> The text was drafted with AI; read it and re-run the commands before filing, because the AI declaration below says that you did.

# [fuzzer-found][mlir][gpu] convert-gpu-to-rocdl lowers gpu.shuffle wrongly when the width is not a power of two (gpu.all_reduce drops values in partial subgroups)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`all-reduce.mlir`:
```mlir
gpu.module @kernels {
  gpu.func @sum(%out: memref<?xi32, #gpu.address_space<global>>) kernel {
    %c1 = arith.constant 1 : i32
    %id = gpu.thread_id x
    %i = arith.index_cast %id : index to i32
    %v = arith.addi %i, %c1 : i32
    %s = gpu.all_reduce add %v uniform {} : (i32) -> i32
    memref.store %s, %out[%id] : memref<?xi32, #gpu.address_space<global>>
    gpu.return
  }
}
```

Command:
```console
$ mlir-opt all-reduce.mlir --pass-pipeline='builtin.module(gpu.module(convert-gpu-to-rocdl{arch=gfx90a}))'
```

The pass expands `gpu.all_reduce` into `gpu.shuffle xor` ops first. For a partial subgroup, their `width` is the number of work items in it. I ran the command on the commit above.

## Expected behaviour

With `n` work items, each one stores 1 + ... + `n`.

## Actual behaviour

The pass succeeds, and the sum is wrong for each `n` below 32 that is not a power of two:

| work items | 3 | 4 | 5 | 6 | 7 | 8 | 12 | 13 | 16 | 23 | 31 | 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| expected | 6 | 10 | 15 | 21 | 28 | 36 | 78 | 91 | 136 | 276 | 496 | 528 |
| lowered kernel | **1** | 10 | **1** | **3** | **1** | 36 | **10** | **1** | 136 | **1** | **1** | 528 |

**I have no AMD GPU.** I got these numbers from a small script that interprets the lowered kernel for all lanes of a wave: `mbcnt` is the lane id, and `rocdl.ds_bpermute` reads lane `index / 4`, as its description says. The last IR of `--gpu-lower-to-rocdl-pipeline="arch=gfx90a"` before `gpu-module-to-binary` gives the same wrong sums (tried with 3, 6 and 13; 4, 8 and 32 are right).

The upstream test `@gpu_shuffle` in `mlir/test/Conversion/GPUToROCDL/gpu-to-rocdl.mlir` has an offset of 4 and a width of 23. Its output, interpreted in the same way:

| mode | lanes that get `valid = false` but have a valid source | lanes that get `valid = true` but have none (what they read) |
|---|---|---|
| `xor` | 0, 8 | 19 (lane 23) |
| `idx` | 0 | |
| `up` | | 0–3 (lanes −4 to −1) |
| `down` | 0, 5–8 | 19–22 (lanes 23–26) |

`up` also gives `valid = true` for a negative source when the width is a power of two. The other modes are right then, for lanes below the width.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `gpu.shuffle rocdl`, `ds_bpermute gpu.shuffle`, `GPUShuffleOpLowering`, `gpu.shuffle width power of two`, `gpu.all_reduce ROCDL`, `gpu.all_reduce wrong result`, `convert-gpu-to-rocdl shuffle` on 2026-12-23; no report of this bug found.
- #250419 (open) reports a wrong lowering of `gpu.shuffle up` for a width below 32 in `convert-gpu-to-nvvm`. It is the same op in the other conversion, with another cause.
- PR #221532 (closed 2026-12-24 without a merge) changes another part of the `gpu.all_reduce` expansion, the last store when there are three or more subgroups. The sizes above have one subgroup.
- PR #139105 removed the rotation from the description of `up` and `down`.

## AI Declaration

This bug was found by reading the code, at a place that an AI step of my automated MLIR testing tool had pointed to; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. I ran the reproducers on the reported commit, verified the expected vs. actual output, checked the referenced code lines, and reviewed all text myself.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

The lowering compares the source lane with `(laneId + width) & -width`:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/GPUToROCDL/LowerGpuOpsToROCDLOps.cpp#L478-L506

This rounds up to a multiple of `width` only if `width` is a power of two. With `width` = 6, lane 0 gets the bound (0 + 6) & −6 = 2, so its shuffles with the offsets 2 and 4 are not valid, and the reduction skips them. The comparison is signed, so the negative source of `up` always counts as valid.

The description of the op says that `width` is "the number of lanes that participate in the shuffle" and does not ask for a power of two; that of `gpu.rotate` does. The comment of the pattern has "let width = 32(usually warpsize)". The expansion of `gpu.all_reduce` passes the number of active lanes:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/GPU/Transforms/AllReduceLowering.cpp#L92-L96

**Possible fix direction:**

The result is valid if both the lane and its source are below `width`, compared as unsigned numbers. As a local experiment I did that. All sums above are then right. The tests in `Dialect/GPU`, `Dialect/XeGPU`, `Conversion/GPUCommon` and `Conversion/GPUToROCDL` still pass, except for `gpu-to-rocdl.mlir`, whose CHECK lines contain the present sequence.

</details>
