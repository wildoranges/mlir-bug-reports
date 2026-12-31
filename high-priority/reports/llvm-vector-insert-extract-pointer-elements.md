> **Draft note (delete before filing).** Draft, not filed. F395, high priority. The campaign thread asks for a sign-off per batch of high-priority bugs before filing ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15)).
> High because `mlir-translate --import-llvm` crashes on valid IR that existing code writes: on an unmodified test of LLVM and on the output of Clang for a C loop that stores addresses.
> Against it: Clang gave this output only with an AArch64 option that is hidden and off by default. With default options, five C loops over arrays of pointers, the one below included, did not give it for four AArch64 and RISC-V target settings. `--sparsifier` crashes too, but on tests that I changed to pointer elements; no real program was found that brings scalable vectors of pointers into an MLIR pipeline.
> Only builds with assertions were run.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][llvm] The verifiers of llvm.intr.vector.insert and llvm.intr.vector.extract assert on vectors of pointers (mlir-translate --import-llvm crashes on valid LLVM IR)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`insert.ll`:
```llvm
define <vscale x 4 x ptr> @insert(<vscale x 4 x ptr> %v, <vscale x 2 x ptr> %s) {
  %r = call <vscale x 4 x ptr> @llvm.vector.insert.nxv4p0.nxv2p0(<vscale x 4 x ptr> %v, <vscale x 2 x ptr> %s, i64 0)
  ret <vscale x 4 x ptr> %r
}
declare <vscale x 4 x ptr> @llvm.vector.insert.nxv4p0.nxv2p0(<vscale x 4 x ptr>, <vscale x 2 x ptr>, i64)
```

`extract.mlir`:
```mlir
func.func @mixed_vect(%2: vector<[4]x!llvm.ptr>) {
  %4 = llvm.intr.vector.extract %2[0] : vector<8x!llvm.ptr> from vector<[4]x!llvm.ptr>
  return
}
```

Commands:
```console
$ mlir-translate --import-llvm insert.ll
$ mlir-opt extract.mlir
$ mlir-translate --import-llvm llvm/test/CodeGen/AArch64/sve-masked-scatter.ll
```

The third input is an unmodified LLVM test. `extract.mlir` is one op of `@mixed_vect` in `mlir/test/Dialect/LLVMIR/roundtrip.mlir`; I changed the element type from `f32` to `!llvm.ptr` and made the operand a function argument. (Its result is poison for vscale = 1, as in the original test; the two `.ll` files fit for every vscale.) I ran the commands on the commit above.

**How such IR arises.** The loop vectorizer writes this intrinsic for a loop that stores addresses:

```c
void store_address(void **restrict x, long n) {
  for (long i = 0; i < n; i++)
    x[i] = &x[i];
}
```

`clang -O3 --target=aarch64-linux-gnu -march=armv9.4-a+sve2p1 -mllvm -aarch64-enable-subreg-liveness-tracking -S -emit-llvm` (Clang 24.0.0git) gives two calls of `@llvm.vector.insert.nxv4p0.nxv2p0`, and `mlir-translate --import-llvm` crashes on the output. The option is off by default, and I did not see these calls without it. `@store_address` in `llvm/test/Transforms/LoopVectorize/AArch64/multi-vector-mem-ops.ll` is the same loop. If the loop stores integers instead, the output is imported.

## Expected behaviour

The IR is accepted, as with `f32` or `i64` elements. The LangRef allows pointers as elements of vectors, and both intrinsics take any vector (`llvm_anyvector_ty`). In MLIR the operands of both ops are `LLVM_AnyVector`, which includes vectors of pointers; the LLVM dialect documentation gives `vector<42 x !llvm.ptr>` as an example of a compatible type, although another list on that page names only integer and float elements.

## Actual behaviour

All three commands crash with the same assertion. For `insert.ll`:

```
mlir/lib/IR/Types.cpp:125: unsigned int mlir::Type::getIntOrFloatBitWidth() const: Assertion `isIntOrFloat() && "only integers and floats have a bitwidth"' failed.
...
#12 mlir::Type::getIntOrFloatBitWidth() const mlir/lib/IR/Types.cpp:126:22
#13 mlir::LLVM::vector_insert::getVectorBitWidth(mlir::Type) tools/mlir/include/mlir/Dialect/LLVMIR/LLVMVectorIntrinsicOps.h.inc:6347:9
#14 mlir::LLVM::vector_insert::verifyInvariantsImpl() tools/mlir/include/mlir/Dialect/LLVMIR/LLVMVectorIntrinsicOps.cpp.inc:8800:34
```

Vectors of a fixed length and vectors of `!llvm.byte<8>` crash too.

`--convert-vector-to-llvm` also creates such ops: from `vector.scalable.insert` and `vector.scalable.extract`, and from a `vector.shape_cast` between scalable vectors, when the elements are pointers. It then crashes in the same way when the lowered op is verified, and so does the whole `--sparsifier` pipeline. For example:

```mlir
func.func @f32_increase_trailing_scalable_dim(%arg0: vector<4x[2]x!llvm.ptr>) -> vector<2x[4]x!llvm.ptr>
{
  %res = vector.shape_cast %arg0: vector<4x[2]x!llvm.ptr> to vector<2x[4]x!llvm.ptr>
  return %res: vector<2x[4]x!llvm.ptr>
}
```

This is a test of `mlir/test/Dialect/Vector/vector-shape-cast-lowering-scalable-vectors.mlir` with `!llvm.ptr` instead of `f32`; with `f32` both runs succeed.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. This is one of the high-priority bugs from my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `mlir "llvm.intr.vector.extract"`, `mlir "llvm.intr.vector.insert" pointer`, `mlir getIntOrFloatBitWidth "vector_insert"`, `mlir vector.scalable.extract ptr`, `mlir "only integers and floats have a bitwidth" LLVM vector`, `mlir import-llvm scalable vector pointer crash`, `"getVectorBitWidth" "llvm.intr.vector"`, `"mlir-translate" "llvm.vector.insert" ptr`, `"LLVM_vector_extract" pointer mlir` on 2026-12-25; no report of this bug found.
- PR #220898 changed the same two functions to prevent an overflow of the size; the call that asserts was there before.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

Both ops verify that their vectors are not bigger than 2^17 bits. The helper calls `getIntOrFloatBitWidth` on the element type, which must be an integer or a float; the size of a pointer depends on the data layout:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/include/mlir/Dialect/LLVMIR/LLVMIntrinsicOps.td#L1792-L1801

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/include/mlir/Dialect/LLVMIR/LLVMIntrinsicOps.td#L1833-L1842

`isCompatibleVectorType`, the predicate of `LLVM_AnyVector`, accepts `LLVMPointerType` and `LLVMByteType` elements:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/LLVMIR/IR/LLVMTypes.cpp#L958-L971

**Possible fix direction:**

Take the size of other element types from the data layout, or skip the check for them. Both ops have a copy of the helper. I have not tried it.

</details>
