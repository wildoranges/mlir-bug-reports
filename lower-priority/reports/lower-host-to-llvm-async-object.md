> Draft, not filed. I do not plan to file it unless someone asks. F434.
> Lower because upstream runs `lower-host-to-llvm` only in a test pipeline (`test-spirv-cpu-runner-pipeline`).
> [#256379](https://github.com/llvm/llvm-project/issues/256379) (open, not ours) is another assertion in the same pattern. This one could be a comment there.

# [fuzzer-found][mlir][spirv] lower-host-to-llvm takes the async object of gpu.launch_func for a kernel argument, and asserts when it is a pointer and the argument is a memref

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`stream.mlir`:
```mlir
module attributes {gpu.container_module, spirv.target_env = #spirv.target_env<#spirv.vce<v1.0, [Shader], [SPV_KHR_variable_pointers]>, #spirv.resource_limits<max_compute_workgroup_invocations = 128, max_compute_workgroup_size = [128, 128, 64]>>} {
  spirv.module @__spv__foo Logical GLSL450 requires #spirv.vce<v1.0, [Shader], [SPV_KHR_variable_pointers]> {
    spirv.GlobalVariable @bar_arg_0 bind(0, 0) : !spirv.ptr<!spirv.struct<(!spirv.array<6 x i32, stride=4> [0])>, StorageBuffer>
    spirv.func @bar() "None" attributes {workgroup_attributions = 0 : i64} {
      %0 = spirv.mlir.addressof @bar_arg_0 : !spirv.ptr<!spirv.struct<(!spirv.array<6 x i32, stride=4> [0])>, StorageBuffer>
      spirv.Return
    }
    spirv.EntryPoint "GLCompute" @bar
    spirv.ExecutionMode @bar "LocalSize", 1, 1, 1
  }
  gpu.module @foo {
    gpu.func @bar(%arg0: memref<6xi32>) kernel attributes {spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [1, 1, 1]>} {
      gpu.return
    }
  }
  func.func @main(%stream: !llvm.ptr) {
    %buffer = memref.alloc() : memref<6xi32>
    %one = arith.constant 1 : index
    gpu.launch_func <%stream : !llvm.ptr> @foo::@bar blocks in (%one, %one, %one)
        threads in (%one, %one, %one) args(%buffer : memref<6xi32>)
    return
  }
}
```

Command:
```console
$ mlir-opt stream.mlir --lower-host-to-llvm
```

This is the first test of `mlir/test/Conversion/SPIRVToLLVM/lower-host-to-llvm-calls.mlir`. I only added the function argument `%stream` and the async object `<%stream : !llvm.ptr>`. I ran the commands on the commit above.

The same change to `mlir/test/Integration/GPU/SPIRV/double.mlir` gives the same assertion with the pipeline of that test:

```console
$ mlir-opt double-stream.mlir --test-spirv-cpu-runner-pipeline
```

## Expected behaviour

The pattern copies the buffers of the kernel operands and respects the queue that the async object stands for, or it rejects such a launch with a diagnostic.

## Actual behaviour

```
Casting.h:561: decltype(auto) llvm::cast(const From &) [To = mlir::LLVM::LLVMStructType, From = mlir::Type]: Assertion `isa<To>(Val) && "cast<Ty>() argument of incompatible type!"' failed.
...
#12 mlir::MemRefDescriptor::MemRefDescriptor(mlir::Value) MemRefBuilder.cpp:31:15
#13 (anonymous namespace)::GPULaunchLowering::matchAndRewrite(mlir::gpu::LaunchFuncOp, mlir::gpu::LaunchFuncOpAdaptor, mlir::ConversionPatternRewriter&) const ConvertLaunchFuncToLLVMCalls.cpp:213:30
```

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `GPULaunchLowering`, `ConvertLaunchFuncToLLVMCalls`, `gpu.launch_func asyncObject`, `MemRefDescriptor launch_func assertion spirv`, `lower-host-to-llvm crash` on 2026-12-28; no report of this bug found.
- #256379 (open) is an assertion in the same pattern on a memref argument with a dynamic size. The pattern passes an empty list of dynamic sizes there. That input has no async object.
- #195434 (open) is about the async object in `gpu-to-llvm`, another conversion.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observations:**

The pattern takes the converted kernel arguments from the end of the operand list:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Conversion/SPIRVToLLVM/ConvertLaunchFuncToLLVMCalls.cpp#L196-L213

But the optional `asyncObject` comes after the kernel operands:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/GPU/IR/GPUOps.td#L631-L632

So the values are off by one, and the last one is the async object. The type check just above uses `launchOp.getKernelOperand`, which returns the right operand, so it passes. If the async object is a memref of the same type as the argument, there is no assertion, and the output copies the buffer of the async object instead of the argument.

An asynchronous launch that returns a token (`gpu.launch_func async`) asserts in this pattern, too: `incorrect # of replacement values`, because the call that replaces it has no result. That needs a change of its own, unless the pattern rejects both kinds of asynchronous launches.

**Possible fix direction (not tried):**

Use `adaptor.getKernelOperands()`. This is about the assertion only; the launch would still not be queued on the async object. Or reject asynchronous launches at the start of the pattern.

</details>
