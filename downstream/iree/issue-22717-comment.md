> **Draft comment for iree-org/iree#22717 (not posted).** F326. The issue has the f16 matmul and the same error on the same target, but no cause; it is open and has no answer as of 2026-12-24.
> This adds a program without torch, the passes that create the op, an i8 case and the state on the newest nightly. See also [../../upstream-comments/242196.md](../../upstream-comments/242196.md). The text was drafted with AI; read it and re-run the commands before posting.

This still happens with 3.16.0rc20261223 (`190cf30896f5`). The same without torch:

```mlir
func.func @main(%a: tensor<64x64xf16>, %b: tensor<64x64xf16>) -> tensor<64x64xf16> {
  %zero = arith.constant 0.0 : f16
  %empty = tensor.empty() : tensor<64x64xf16>
  %fill = linalg.fill ins(%zero : f16) outs(%empty : tensor<64x64xf16>) -> tensor<64x64xf16>
  %0 = linalg.matmul ins(%a, %b : tensor<64x64xf16>, tensor<64x64xf16>) outs(%fill : tensor<64x64xf16>) -> tensor<64x64xf16>
  return %0 : tensor<64x64xf16>
}
```

```console
$ iree-compile matmul.mlir --iree-hal-target-backends=vulkan-spirv -o out.vmfb
matmul.mlir:1:1: error: failed to legalize operation 'vector.bitcast': %40 = "vector.bitcast"(%19) : (vector<4xf16>) -> vector<2xi32>
```

The input has no `vector.bitcast`. According to `--mlir-print-ir-after-all`, two passes create them:

- `iree-codegen-canonicalize-scf-for` packs loop-carried vectors with more than 4 elements into `i32` (`PackForOpInductionVarVector` in `ForOpCanonicalization.cpp`): `vector<8xf16>` to `vector<4xi32>`.
- `iree-spirv-vectorize-load-store` loads and stores `vector<4xf32>` and casts it to and from `vector<8xf16>`.

Neither of them looks at the target. The default target, `vp_android_baseline_2022`, has no 16-bit types (`compute = fp32|int32, storage = b32`). The conversion to SPIR-V therefore keeps each f16 in an f32, the two sides of the cast no longer have the same number of bits, and the upstream pattern for `vector.bitcast` does not match on purpose. With `--iree-vulkan-target=valhall` the program compiles.

i8 is affected as well: `@nonzero_init` of `GlobalOptimization/test/convert_qdq_to_integer_math_negative.mlir` stops at `vector<1xi32>` to `vector<4xi8>`. llvm/llvm-project#242196 (open) adds a conversion for integers. I ran that change on the two casts alone: it converts the i8 one, but not f16, so it does not fix this issue. #25261 is in the nightly above and does not change either case.

I came across this while following up on a test program of an automated MLIR testing tool that I am developing; AI was used to investigate it and to draft this comment. I ran the commands and reviewed the text myself.
