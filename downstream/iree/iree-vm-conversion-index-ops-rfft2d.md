> **Draft note (delete before filing).** For iree-org/iree, not llvm-project. F497. Not filed.
> High priority: `iree-compile` crashes on an unmodified upstream test function, and the op that it stops at is written by `tosa-to-linalg`; static sizes do not compile for the GPU backends. Against it: no frontend that writes a dynamic height or width was found. Read iree#21736 and iree#19110 first.
> The text was drafted with AI; read it and re-run the commands before filing. The headings are those of IREE's bug report form (component: Compiler).

# tosa.rfft2d: iree-vm-conversion asserts on a dynamic height or width, and static sizes do not compile for the GPU backends, because index dialect ops are not converted

## What happened?

`iree-compile` asserts on a `tosa.rfft2d` whose height or width is dynamic. The upstream `tosa-to-linalg` halves these sizes with `index.divu`, and `iree-vm-conversion` does not convert the `index` dialect.

With static sizes the program compiles for `llvm-cpu` and fails for `vulkan-spirv`, `cuda` and `rocm`, because `tosa-to-linalg` also writes `index.mul` and `index.remu` into the body of the `linalg.generic`, and only the `llvm-cpu` backend converts them.

## Steps to reproduce your issue

`rfft2d.mlir`, the function `@test_dynamic_rfft2d` of `mlir/test/Conversion/TosaToLinalg/tosa-to-linalg.mlir` in llvm-project, without its comments:

```mlir
func.func @test_dynamic_rfft2d(%arg0: tensor<?x?x?xf32>) -> (tensor<?x?x?xf32>, tensor<?x?x?xf32>) {
  %output_real, %output_imag = "tosa.rfft2d"(%arg0) <{}> : (tensor<?x?x?xf32>) -> (tensor<?x?x?xf32>, tensor<?x?x?xf32>)
  return %output_real, %output_imag : tensor<?x?x?xf32>, tensor<?x?x?xf32>
}
```

```console
$ iree-compile rfft2d.mlir --iree-input-type=tosa --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=generic -o /dev/null
DialectConversion.cpp:3799: SmallVector<Value> mlir::TypeConverter::materializeTargetConversion(OpBuilder &, Location, TypeRange, ValueRange, Type) const: Assertion `TypeRange(ValueRange(result)) == resultTypes && "callback produced incorrect number of values or values with " "incorrect types"' failed.
```

The stack has `IREE::VM::ConversionPass::runOnOperation()`. A dynamic height alone (`tensor<1x?x16xf32>`) or a dynamic width alone (`tensor<1x8x?xf32>`) is enough. With static sizes (`tensor<5x8x16xf32>`) or with only the batch size dynamic (`tensor<?x8x16xf32>`) this command succeeds.

For `tensor<5x8x16xf32>`, `--iree-hal-target-backends=vulkan-spirv` ends with `error: failed to legalize operation 'index.mul'`; `cuda` (`--iree-cuda-target=sm_60`) and `rocm` (`--iree-rocm-target=gfx942`) end with `error: LLVM Translation failed for operation: builtin.unrealized_conversion_cast`.

## Version information

IREE `d7527a5cff72` (2026-12-11) with its llvm-project `d894eac40`, `iree-compile` with assertions, x86_64 Linux. `Conversion.cpp` and `TypeConverter.cpp` of the VM dialect have no commit on `main` since then (looked up on 2026-12-28); I did not build `main`.

## Additional context

Two `index.divu` ops are still in the host code when `iree-vm-conversion` begins:

```
%11 = index.divu %2, %c2
%12 = index.divu %3, %c2
```

`iree-vm-conversion` [has no patterns for the `index` dialect](https://github.com/iree-org/iree/blob/d7527a5cff72/compiler/src/iree/compiler/Dialect/VM/Transforms/Conversion.cpp#L160-L162). The result of `index.divu` therefore stays `index`, and the integer target materialization [returns it unchanged](https://github.com/iree-org/iree/blob/d7527a5cff72/compiler/src/iree/compiler/Dialect/VM/Conversion/TypeConverter.cpp#L111-L113). This is from the source and the stack; I did not step through it.

After `--compile-to=input` I replaced all `index` ops by the `arith` ops. The dynamic program then compiles for `llvm-cpu` and `vulkan-spirv`, and the static one for `vulkan-spirv`, `cuda` and `rocm`. So converting the `index` ops to `arith` at the end of the TOSA input pipeline would mend both; `index` patterns in `iree-vm-conversion` alone would leave the GPU backends as they are.

Related:
- #19110 reports the same assertion text for a GPT model. The model came from ONNX, which IREE does not import through TOSA, so the trigger there is another one.
- #21736 reports `'vm.trunc.i64.i32' op operand #0 must be 64-bit signless integer, but got 'index'` from the VM conversion, for a matmul with a custom backend. It does not say where the `index` value comes from.
- The two `index.divu` ops came with llvm/llvm-project#212293 (merged 2026-07-30).

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.
