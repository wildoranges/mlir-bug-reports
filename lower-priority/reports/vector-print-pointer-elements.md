> Draft, not filed. I do not plan to file it unless someone asks. F398.
> Lower because `vector.print` is described as an op for testing and debugging, and I found nothing that prints a vector of pointers: neither in the upstream code that creates `vector.print` (`SparseTensorRewriting.cpp`, `VectorToArmSME.cpp`, `VectorToSCF.cpp`) nor in the code of IREE, torch-mlir, onnx-mlir and Triton.
> The `--sparsifier` pipeline runs this pass and ends with the same error, but the input is an upstream test that I changed.
> The input is legal by the op as it is defined. The maintainers may still prefer to tighten the op, which would change the types that it accepts.

# [fuzzer-found][mlir][vector] convert-vector-to-scf turns vector.print of a vector of pointers into prints of scalars that vector.print does not take (invalid IR)

## LLVM version and environment

- Commit: `d2441c0cada629cafc732e39c68225df0f86ecce` (2026-12-22)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`pointer.mlir`:
```mlir
func.func @vector_print_vector(%arg0: vector<2x2x!llvm.ptr>) {
  vector.print %arg0 : vector<2x2x!llvm.ptr>
  return
}
```

Command:
```console
$ mlir-opt pointer.mlir --convert-vector-to-scf
```

The function is `@vector_print_vector` of `mlir/test/Conversion/VectorToSCF/vector-to-scf.mlir`; I only changed the element type from `f32` to `!llvm.ptr`. I ran the command on the commit above.

## Expected behaviour

The pass writes valid IR, or leaves the op alone. The input is valid: the operand constraint of `vector.print` accepts vectors of any element type, and its description does not restrict the elements. With `f32` elements the pass writes one `vector.print` of a scalar in the inner loop, which prints the elements one by one.

## Actual behaviour

The pass succeeds, and the verifier refuses what it wrote:

```
pointer.mlir:2:3: error: 'vector.print' op operand #0 must be , but got '!llvm.ptr'
  vector.print %arg0 : vector<2x2x!llvm.ptr>
  ^
pointer.mlir:2:3: note: see current operation: "vector.print"(%7) <{punctuation = #vector.punctuation<no_punctuation>}> : (!llvm.ptr) -> ()
```

The same happens with elements of type `!ptr.ptr<#ptr.generic_space>`, `!llvm.byte<8>` and `!spirv.ptr<i32, Function>`, and with `vector<[4]x!llvm.ptr>`.

The error message also lacks the list of types ("must be , but got"), because the type constraint of the operand has no summary.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the lower-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/lower-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `DecomposePrintOpConversion`, `mlir vector.print "llvm.ptr"`, `"vector.print" "op operand #0 must be , but got"`, `mlir vector.print pointer element convert-vector-to-scf`, `mlir vector.print crash VectorToSCF`, `mlir "vector.print" unsupported element type`, `"vector.print" "vector<" "x!llvm.ptr>"`, `"vector.print" "invalid IR" VectorToSCF`, `"vector.print" "AnyVectorOfAnyRank" mlir` on 2026-12-25; no report of this bug found.
- PR #74410 (merged in 2023) fixed other invalid IR from the same pattern, an `arith.extsi` from `i32` to `i32`.

## AI Declaration

This bug was found with an automated MLIR testing tool that I am developing. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**Verified observation:**

`DecomposePrintOpConversion` takes a vector of any element type and prints each element with a `vector.print` of a scalar:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/lib/Conversion/VectorToSCF/VectorToSCF.cpp#L845-L848

`vector.print` accepts vectors of any element type, but scalars only if they are integers, indices or floats:

https://github.com/llvm/llvm-project/blob/d2441c0cada629cafc732e39c68225df0f86ecce/mlir/include/mlir/Dialect/Vector/IR/VectorOps.td#L2984-L2990

**Possible fix direction:**

Return failure from the pattern when the element type is none of these, as it does for scalable vectors with two or more dimensions, or tighten the operand constraint so that the verifier refuses such vectors. I have not tried it.

</details>
