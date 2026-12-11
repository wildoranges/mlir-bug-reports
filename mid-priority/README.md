# Mid-priority bugs

30 bugs between the high- and the lower-priority lists. The tier follows the distinction pingshiyu drew in the
campaign thread ([#13](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/13)):
the IR uses the dialects in the canonical way and the behaviour is clearly wrong, but the bug misses one of the
high-priority criteria from [#8](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8).

Every entry here
- happens in a registered pass that real pipelines run, on valid IR (criterion a);
- has unambiguous wrong behaviour: a crash, invalid IR or a wrong result, not the precision of an approximation or the
  sign of a zero (criterion c);
- uses the operations as documented: no dialect combinations that are not designed to mix, no test passes or test
  dialects, no sentinel or extreme values.

What is missing is criterion b: I found nothing that produces the triggering input. Where a producer is likely but not
shown, the Note column says so.

**Handling.** These are not filed. Following the thread ([#15](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/15),
[#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16),
[#19](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/19),
[#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)),
mid-priority bugs would be filed only after maintainers of the area agree in the campaign thread and someone commits to
triage and review them, at the rate agreed there. Until then they stay in this list. The same data is in
[findings.csv](findings.csv); reproducers are available on request.

Entries with an ID up to F115 were reproduced on `llvm-project` `main` `8445b527` (2026-11-16), or on `a60677dc`
(2026-11-12) where `opt` is needed (F056, F057); the others on
`0ce2d14e6179` (2026-12-11), unless the Note column says otherwise.

| ID | Bug | Area | Pass | Symptom | How it is reached | Input | Note |
|---|---|---|---|---|---|---|---|
| F010 | AffineInlinerInterface never checks affine.apply, so inlining into affine.for can put a loop IV in a symbol position (invalid IR) | Affine/IR | inline | invalid IR | registered pass | similar input in upstream tests |  |
| F019 | to_tensor/to_buffer dim folders create memref.dim/tensor.dim on operands those ops reject (invalid IR after --canonicalize) | Bufferization/IR | canonicalize | invalid IR | registered pass | hand-written |  |
| F028 | getOriginalVectorValue looks through broadcasts that change the element count (crash) | Conversion/ArithToAMDGPU | convert-arith-to-amdgpu{arch=gfx950} | crash | registered pass | similar input in upstream tests |  |
| F029 | ConstantScalarOpPattern hard-casts constant attributes it does not model (assertion failure on dense_resource constants) | Conversion/ArithToSPIRV | convert-arith-to-spirv | crash | registered pass | hand-written |  |
| F034 | convert-func-to-llvm drops the inherent `dlti` attribute of func.func, so later DLTI queries see the module's value (miscompile) | Conversion/FuncToLLVM | convert-func-to-llvm, canonicalize | wrong result | registered pass | hand-written |  |
| F036 | AllocaScopeOpLowering branches with unconverted types when alloca_scope returns index or memref (invalid IR) | Conversion/MemRefToLLVM | finalize-memref-to-llvm, convert-to-llvm | invalid IR | registered pass | similar input in upstream tests | Also reported as #246572; fixed by #247907 (merged 2026-12-03); does not reproduce on 0ce2d14e. |
| F038 | memref.distinct_objects lowering emits `separate_storage` for views of one allocation, so LLVM treats all accesses to it as no-alias (miscompile) | Conversion/MemRefToLLVM | expand-strided-metadata, finalize-memref-to-llvm, llvm opt -O2 (BasicAA) | wrong result | registered pass | hand-written |  |
| F045 | convert-vector-to-gpu rebuilds scf.for without the `unsigned` flag -> miscompile of unsigned loops | Conversion/VectorToGPUCommon | convert-vector-to-gpu, convert-scf-to-cf | wrong result | registered pass | similar input in upstream tests |  |
| F046 | convert-vector-to-llvm lowers n-D vector.expandload / vector.compressstore to the 1-D-only LLVM intrinsics (invalid IR) | Conversion/VectorToLLVM | convert-vector-to-llvm | invalid IR | registered pass | similar input in upstream tests | Also reported as #248957 (open; #249237 was closed as its duplicate). |
| F053 | gpu-async-region adds an async token to a stream-based gpu.launch_func (invalid IR) | GPU/Transforms | gpu-async-region | invalid IR | registered pass | produced by existing code |  |
| F055 | index.casts/index.castu range inference ignores 32-bit index when casting from index, so int-range-optimizations folds to the 64-bit-only value (miscompile) | Index/IR | int-range-optimizations | wrong result | registered pass | hand-written |  |
| F056 | Non-trivial unswitching creates a `phi token` for an exit block with a token-typed landingpad (invalid IR, crash at -O3) | LLVM Transforms/Scalar | loop-mssa(simple-loop-unswitch<nontrivial>), default<O3> | invalid IR | registered pass | similar input in upstream tests |  |
| F057 | sink() asserts on a token value that is used outside the loop without an LCSSA PHI (crash) | LLVM Transforms/Scalar | loop-mssa(licm) | crash | registered pass | similar input in upstream tests |  |
| F058 | --canonicalize makes llvm.landingpad invalid: a llvm.mlir.zero clause is replaced by an equal llvm.mlir.constant | LLVMIR/IR | canonicalize | invalid IR | registered pass | hand-written |  |
| F074 | Alloca-scope hoisting in `-canonicalize` moves a per-team private alloca out of `omp.teams`, so teams share it (wrong result) | MemRef/IR | canonicalize | wrong result | registered pass | hand-written |  |
| F075 | Alloca-scope hoisting in `-canonicalize` moves allocas out of an `omp.target` region (invalid IR) | MemRef/IR | canonicalize | invalid IR | registered pass | hand-written |  |
| F076 | memref.distinct_objects is invisible to BufferViewFlowAnalysis -> use-after-free (optimize-allocation-liveness), dangling stack buffer (promote-buffers-to-stack), shared buffer (buffer-loop-hoisting) | MemRef/IR | buffer-deallocation-pipeline, optimize-allocation-liveness, promote-buffers-to-stack, buffer-loop-hoisting | wrong result | registered pass | similar input in upstream tests |  |
| F084 | `omp-stack-to-shared` ignores allocas passed as variadic call arguments and leaves them on the stack | OpenMP/Utils | omp-stack-to-shared | wrong result | registered pass | hand-written |  |
| F099 | tensor.cast to a slice inside scf.for becomes sparse_tensor.convert (cannot convert to a sparse tensor slice) | SparseTensor/Transforms | pre-sparsification-rewrite | invalid IR | registered pass | hand-written |  |
| F102 | tensor.pad bufferization builds an all-symbol `affine.apply` from affine IVs, which is invalid IR since the #128289 verifier | Tensor/Transforms | one-shot-bufferize | invalid IR | registered pass | hand-written |  |
| F112 | transfer_read broadcast lowering emits invalid vector.broadcast for scalable vectors (dimension mismatch) | Vector/Transforms | convert-vector-to-llvm | invalid IR | registered pass | produced by existing code |  |
| F133 | UBToLLVM does not derive the index bitwidth from DLTI (`llvm.call` operand type mismatch) | Conversion/UBToLLVM | convert-ub-to-llvm, convert-to-llvm | invalid IR | registered pass | hand-written | Not in LLVM 23.1.3. |
| F137 | convert-xegpu-to-xevm casts the converted result of a one-element xegpu.dpas_mx to VectorType, but the type converter turned it into a scalar (crash) | Conversion/XeGPUToXeVM | xegpu-sg-to-lane-distribute, convert-xegpu-to-xevm | crash | registered pass | hand-written | Also through the pass order of gpu-lower-to-xevm-pipeline (M = 1 subgroup dpas_mx). |
| F140 | CallOpSignatureConversion rebuilds func.call from callee, types and operands only, dropping its arg_attrs and res_attrs | Func/Transforms | arith-emulate-wide-int | wrong result | registered pass | hand-written | Any pass that uses populateCallOpTypeConversionPattern drops call-site argument attributes. The call conversion is run by torch-mlir (backend type conversion), onnx-mlir (ONNX to Krnl) and IREE; no producer found that puts argument attributes on func.call before them. |
| F149 | FoldAccOnDeviceOpConversion (acc-specialize-for-device) aborts on a non-constant acc.on_device when no device types are given, and builds arith.constant/arith.cmpi with non-signless device types (crash / invalid IR) | OpenACC/Transforms | acc-specialize-for-device | crash | registered pass | hand-written | Regression from #240227 (not in LLVM 23.1.3). |
| F157 | CompositeExtractOp::fold aborts in CompositeType::getNumElements on a cooperative matrix (crash) | SPIRV/IR | canonicalize | crash | registered pass | hand-written |  |
| F160 | ConvertLoad builds spirv.IAdd with i32 for i64 AccessChain indices (verifier error) | SPIRV/Transforms | spirv-unify-aliased-resource | invalid IR | registered pass | hand-written |  |
| F162 | calculateBoundsOffset ignores element strides for non-array map sections (wrong section origin offset) | Target/LLVMIR | mlir-runner (OpenMP translation to LLVM IR) | wrong result | registered pass | hand-written |  |
| F174 | StepOp::inferResultRanges leaves scalable results unset, folding scf.if to a wrong constant (miscompile) | Vector/IR | int-range-optimizations | wrong result | registered pass | hand-written | The linalg vectorizer emits scalable vector.step (Linalg/vectorization/extract.mlir); the missing range is in InferIntRangeInterface, so every integer-range user sees it. IREE runs integer-range optimization only in its GPU and SPIR-V pipelines, whose vectors are not scalable; no pipeline found that runs it on scalable code. |
| F182 | setupMultiReductionResultLayout reuses a consumer SliceAttr parent without clamping lanes (invalid lane_layout attributes) | XeGPU/Transforms | xegpu-propagate-layout | invalid IR | registered pass | hand-written |  |
