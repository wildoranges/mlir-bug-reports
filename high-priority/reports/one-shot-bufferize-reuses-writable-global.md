> **Draft note (delete before filing).** Draft, not filed. F610, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High: `one-shot-bufferize` is a production pass, and it produces a silent wrong result shown by execution (`4.0` instead of `0.0`).
> Against it: the input is a modified upstream test (`global-memref.mlir`, four edits); no upstream pass or downstream compiler was found that emits a mutable, initialized `memref.global` with `alignment = 64` (mutable globals emitted from `ml_program.global` and Wasm have no alignment attribute and only match with `buffer-alignment=0`); four conditions have to coincide (mutable initialized global, alignment matching `buffer-alignment`, identical initial value attribute, and a store before the tensor constant is read); the function mixes `memref` stores with a tensor constant (`Passes.td` notes that running One-Shot Bufferize after a partial bufferization pass is currently not supported, though this input does not come from a partial bufferization pass and contains no `to_tensor` or `to_buffer` ops); execution was only run on llvm-project's build; and no real program or whole compilation was found.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][Bufferization] one-shot-bufferize replaces a tensor arith.constant with a read from an existing mutable memref.global (silent wrong result)

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

Caveats up front: this input is modified from an upstream test, not from a real program. Triggering the bug with default pass options requires four conditions together: a mutable `memref.global` with an initial value, an `alignment` matching `buffer-alignment` (default 64; an unaligned mutable global hits the same bug with `buffer-alignment=0`), an `arith.constant` tensor with the exact same initial-value attribute, and a write to the mutable global before reading the tensor constant. The function mixes `memref` operations and a tensor constant; `Passes.td` notes that running One-Shot Bufferize after a partial bufferization pass is currently not supported, although this input has no `bufferization.to_tensor`/`to_buffer` ops. No upstream pass or downstream compiler was found that emits a mutable initialized `memref.global` with `alignment = 64`.

`aligned.mlir` is `@test1DMemref` of `mlir/test/mlir-runner/global-memref.mlir` (with its print declarations and `@gv0`, comments removed) with four edits: added `-> f32` return type, added `%cst = arith.constant` and `tensor.extract`, changed `return` to `return %r : f32`, and added `alignment = 64` to `@gv0`:

```mlir
func.func private @printMemrefF32(memref<*xf32>) attributes { llvm.emit_c_interface }
func.func private @printNewline() -> ()
memref.global "private" @gv0 : memref<4xf32> = dense<[0.0, 1.0, 2.0, 3.0]> alignment = 64
func.func @test1DMemref() -> f32 {
  %0 = memref.get_global @gv0 : memref<4xf32>
  %U = memref.cast %0 : memref<4xf32> to memref<*xf32>
  call @printMemrefF32(%U) : (memref<*xf32>) -> ()
  call @printNewline() : () -> ()
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %fp0 = arith.constant 4.0 : f32
  %fp1 = arith.constant 5.0 : f32
  memref.store %fp0, %0[%c0] : memref<4xf32>
  memref.store %fp1, %0[%c2] : memref<4xf32>
  call @printMemrefF32(%U) : (memref<*xf32>) -> ()
  call @printNewline() : () -> ()
  %cst = arith.constant dense<[0.0, 1.0, 2.0, 3.0]> : tensor<4xf32>
  %r = tensor.extract %cst[%c0] : tensor<4xf32>
  return %r : f32
}
```

Commands (inspecting bufferization alone, then lowering as in `global-memref.mlir` and executing with `mlir-runner`):
```console
$ mlir-opt aligned.mlir --one-shot-bufferize
$ mlir-opt aligned.mlir --one-shot-bufferize \
  | mlir-opt --pass-pipeline='builtin.module(func.func(convert-arith-to-llvm),finalize-memref-to-llvm,convert-func-to-llvm,reconcile-unrealized-casts)' \
  | mlir-runner -e test1DMemref -entry-point-result=f32 -shared-libs=libmlir_runner_utils.so,libmlir_c_runner_utils.so
```

Control (`unaligned.mlir`): the exact same file without `alignment = 64` on `@gv0`.

## Expected behaviour

`%cst` is an immutable tensor value defined by its own constant attribute, independent of `@gv0`, so `@test1DMemref` must return `0.000000e+00`. As `mlir/docs/Bufferization.md` states (lines 388–389): `memref.global` buffers that are the result of `arith.constant` ops are never modified.

On `unaligned.mlir` with default options, `--one-shot-bufferize` creates a separate `memref.global "private" constant @__constant_4xf32`, and `mlir-runner` prints `0.000000e+00`.

## Actual behaviour

`--one-shot-bufferize` exits 0 without diagnostic and reuses the mutable `@gv0` for `%cst`:

```mlir
    memref.store %cst, %0[%c0] : memref<4xf32>
    memref.store %cst_0, %0[%c2] : memref<4xf32>
    call @printMemrefF32(%cast) : (memref<*xf32>) -> ()
    call @printNewline() : () -> ()
    %1 = memref.get_global @gv0 : memref<4xf32>
    %2 = memref.load %1[%c0] : memref<4xf32>
    return %2 : f32
```

Executing the lowered IR returns `4.000000e+00` instead of `0.000000e+00`:

```
Unranked Memref base@ = 0x76fdae6fc000 rank = 1 offset = 0 sizes = [4] strides = [1] data = 
[0,  1,  2,  3]

Unranked Memref base@ = 0x76fdae6fc000 rank = 1 offset = 0 sizes = [4] strides = [1] data = 
[4,  1,  5,  3]

4.000000e+00
```

Additional checks run on the same commit:
- `unaligned.mlir` with `--one-shot-bufferize` creates `@__constant_4xf32` (marked `constant`) and returns `0.000000e+00`.
- `unaligned.mlir` with `--one-shot-bufferize=buffer-alignment=0` reuses `@gv0` and returns `4.000000e+00` (while `aligned.mlir` with `buffer-alignment=0` creates `@__constant_4xf32` and returns `0.000000e+00`).
- Running `--sparsifier` on both files returns `0.000000e+00` because an earlier pass folds `tensor.extract` of the constant before bufferization on this input.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `getGlobalFor`, `"one-shot-bufferize" "memref.global"`, `getGlobalFor mutable`, `getGlobalFor constant`, and checked commits to `BufferUtils.cpp` and `Arith/Transforms/BufferizableOpInterfaceImpl.cpp` on 2026-12-29; no report of this bug found.
- Open issue #249394 is a separate bufferization bug with mutable globals (`ml_program.global_load` aliasing a mutable global across a later `global_store`).

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`arith.constant` bufferization calls `bufferization::getGlobalFor`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.cpp#L50-L57

`getGlobalFor` scans existing `memref.global` ops in the module and reuses the first one whose alignment and initial value match, without checking `globalOp.getConstant()`:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/Bufferization/Transforms/BufferUtils.cpp#L109-L121

Globals created by `getGlobalFor` itself are always marked `constant = true` (line 150), so reusing those is safe, but matching a non-`constant` global aliases mutable storage for a constant tensor value. (Note also that `memorySpace` is not checked in that loop when reusing an existing global.)

**Possible fix direction (not tried):**

Skip any `memref.global` where `!globalOp.getConstant()` (and consider also checking that the global's type/memory space matches the requested `memorySpace`).

</details>
