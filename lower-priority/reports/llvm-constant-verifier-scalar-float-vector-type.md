> Draft, not filed. I do not plan to file it unless someone asks. F321.
> Lower because it is a gap in a verifier: the constant is not valid, and the translation to LLVM IR rejects it, so it does not end in wrong code. The assertion in `--canonicalize` needs an `arith.cmpf` on the constant, and nothing was found that writes both.
> I first thought that no pass writes such a constant. One does: `--convert-gpu-to-nvvm`, for f16 `maxf` and `minf` on `!gpu.mma_matrix` (found on 2026-12-23, when a stricter verifier was tried). That is a bug of its own, with a fix of its own: F357 ([draft](../../high-priority/reports/gpu-to-nvvm-mma-min-max-nan-constant.md)); PR #88393 had the fix and was closed without a review. Report that one first.

# [fuzzer-found][mlir][llvm] The verifier of llvm.mlir.constant accepts a scalar floating-point attribute for a vector or array type (--convert-gpu-to-nvvm writes such constants)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`constant.mlir`:
```mlir
func.func @cmp(%a: vector<4xi32>) -> vector<4xi1> {
  %zero = llvm.mlir.constant(0.0 : f64) : vector<4xf64>
  %f = arith.uitofp %a : vector<4xi32> to vector<4xf64>
  %r = arith.cmpf ole, %f, %zero : vector<4xf64>
  return %r : vector<4xi1>
}
```

Commands:
```console
$ mlir-opt constant.mlir
$ mlir-opt constant.mlir --canonicalize
```

An upstream pass writes such a constant as well. `max.mlir`:
```mlir
gpu.module @m {
  gpu.func @max(%a: !gpu.mma_matrix<16x16xf16, "COp">, %b: !gpu.mma_matrix<16x16xf16, "COp">) -> !gpu.mma_matrix<16x16xf16, "COp"> {
    %0 = gpu.subgroup_mma_elementwise maxf %a, %b : (!gpu.mma_matrix<16x16xf16, "COp">, !gpu.mma_matrix<16x16xf16, "COp">) -> !gpu.mma_matrix<16x16xf16, "COp">
    gpu.return %0 : !gpu.mma_matrix<16x16xf16, "COp">
  }
}
```

```console
$ mlir-opt max.mlir --convert-gpu-to-nvvm
```

The first input follows `@test1` of `mlir/test/Dialect/Arith/canonicalize.mlir`, with vectors in place of scalars and the constant written as `llvm.mlir.constant`. I ran the commands on the commit above.

## Expected behaviour

The verifier rejects `llvm.mlir.constant(0.0 : f64) : vector<4xf64>`. The description of the op says that the value of a vector constant must be a dense, sparse or array attribute. The verifier does reject the same thing for an integer (`expected integer type`) and for a struct (`expected array attribute for struct type`).

## Actual behaviour

The first command succeeds. The second one asserts, because `arith` takes the value for a scalar constant:

```
llvm/include/llvm/Support/Casting.h:561: decltype(auto) llvm::cast(const From &) [To = mlir::FloatType, From = mlir::Type]: Assertion `isa<To>(Val) && "cast<Ty>() argument of incompatible type!"' failed.
```

The stack has `CmpFIntToFPConst::matchAndRewrite`. `llvm.mlir.constant(0.0 : f64) : !llvm.array<4 x f64>` is accepted too.

`--convert-gpu-to-nvvm` succeeds on `max.mlir` and writes

```mlir
%6 = llvm.mlir.constant(0x7E00 : f16) : vector<2xf16>
```

Only the translation to LLVM IR rejects these constants: `error: FloatAttr does not match expected type of the constant`.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `llvm.mlir.constant verifier vector FloatAttr`, `llvm.mlir.constant scalar attribute vector type`, `CmpFIntToFPConst`, `FloatAttr does not match expected type of the constant` on 2026-12-23; no report of this bug found.
- PR #218887 (merged 2026-08-31) made this verifier stricter for integers. It says that float attributes keep their behaviour, because a float may be paired with an integer type of the same width; it does not mention vectors.
- PR #88393 (closed on 2025-02-17, not merged) wanted to write a splat in `--convert-gpu-to-nvvm`. The lowering still writes the constant in the same way.

## AI Declaration

This bug was found by reading the code while I was working on an automated MLIR testing tool; the tool itself did not reach it. I know of no real program that hits it. AI was used to read the code, to write the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

A `FloatAttr` goes to `verifyFloatSemantics` with the result type. That function handles float and integer types and returns success for everything else:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/LLVMIR/IR/LLVMConstantOps.cpp#L350-L368

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Dialect/LLVMIR/IR/LLVMConstantOps.cpp#L389-L394

The constant in `--convert-gpu-to-nvvm` comes from `createMinMaxF`, which passes a scalar attribute together with the type of the operands, `vector<2xf16>`:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/GPUToNVVM/WmmaOpsToNvvm.cpp#L333-L350

**Possible fix direction:**

Reject a `FloatAttr` if the result type is a vector or an array. `verifyFloatSemantics` is also used for the elements of dense and array attributes, where the type is the element type, so the check belongs before the call. As a local experiment I did that. The first input is then rejected when it is read. Of the upstream tests in `Dialect/{Arith,Linalg,LLVMIR,MemRef,OpenACC,SPIRV,Tensor,Tosa,Vector}`, `Conversion` and `Target`, only `Conversion/GPUToNVVM/wmma-ops-to-nvvm.mlir` changes: it fails because of the constant above. So the lowering has to write a splat first, and the CHECK lines of that test name the scalar form.

</details>
