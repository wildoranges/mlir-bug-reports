> **Draft note (delete before filing).** For iree-org/iree, not llvm-project. F287. Not filed.
> Low priority: a normal compilation does not bring scalable vectors to these passes, and the report says so. IREE answered a similar report on the same pass (#22976) by turning a crash into an error, since "we currently do not expect LLVM dialect functions in the input".
> The text was drafted with AI; read it and re-run the commands before filing. The headings are those of IREE's bug report form (component: Compiler).

# The element type conversion passes turn scalable vectors into fixed-length ones

## What happened?

`iree-input-conversion-demote-f64-to-f32` changes `vector<[4]xf32>` to `vector<4xf32>`, although the input has no `f64`. The pass succeeds.

I found this in a single pass. In a normal compilation, scalable vectors are created later, in Codegen, so they do not reach these passes. An input that already contains them, such as a hand-written executable, would be affected; I found no example of one.

## Steps to reproduce your issue

`repro.mlir`:

```mlir
func.func @scale(%v: vector<[4]xf32>) -> vector<[4]xf32> {
  %r = arith.addf %v, %v : vector<[4]xf32>
  return %r : vector<[4]xf32>
}
```

```console
$ iree-opt --iree-input-conversion-demote-f64-to-f32 repro.mlir
module {
  func.func @scale(%arg0: vector<4xf32>) -> vector<4xf32> {
    %0 = arith.addf %arg0, %arg0 : vector<4xf32>
    return %0 : vector<4xf32>
  }
}
```

`demote-i64-to-i32`, `promote-f16-to-f32` and `promote-bf16-to-f32` do the same. `demote-f32-to-f16` gives `vector<4xf16>` instead of `vector<[4]xf16>`. For a public function there is a warning that the signature changed. If the vector is only inside the function, there is none.

The function `@fold_insert_slice_into_transfer_write_scalable` of `optimize_tensor_insert_extract_slices.mlir` shows why this matters: after the pass, the slice still has `4 * vscale` columns, but the vector that is written has 4. I read this from the IR and did not execute it.

## Version information

IREE `d7527a5cff72` (2026-12-11), `RelWithDebInfo` with assertions, x86_64 Linux. The source file is the same on `main` @ `83ebda7d00df` (2026-12-22); I did not build `main`.

## Additional context

`PrimitiveTypeConverter` rebuilds the vector type without the scalable dimensions (`compiler/src/iree/compiler/InputConversion/Common/ConvertPrimitiveType.cpp:108`):

```cpp
    addConversion([&](VectorType type) {
      return VectorType::get(type.getShape(),
                             convertType(type.getElementType()));
    });
```

The result differs from the original type, so the op is rewritten even when its element type needs no conversion.

#14962 fixed the same bug in `ConvertBf16ArithToF32.cpp`. As a local experiment I passed `type.getScalableDims()` here as well. The function above then stays as it is, `demote-f32-to-f16` gives `vector<[4]xf16>`, and the tests of the five passes still pass.

I found this with an automated MLIR testing tool that I am developing; some of its steps use AI, and AI was used to draft this report. I ran the commands above and reviewed the text myself.
