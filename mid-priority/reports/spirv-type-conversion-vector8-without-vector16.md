> **Draft note (delete before filing).** Draft, not filed. F507, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: a registered conversion writes invalid IR for a function taken from an upstream test, on the default target environment. No program that sends such a signature to this conversion was found; that decides the tier.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][spirv] convert-func-to-spirv writes invalid IR for vector<8xi32> arguments when the target lacks Vector16

## LLVM version and environment

- Commit: `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Build: `RelWithDebInfo` with `LLVM_ENABLE_ASSERTIONS=ON`
- Platform: `x86_64` Linux

## Reproducer

`simple-vector-8.mlir`:
```mlir
func.func @simple_vector_8(%arg0 : vector<8xi32>) -> vector<8xi32> {
  return %arg0 : vector<8xi32>
}
```

Command:
```console
$ mlir-opt simple-vector-8.mlir --convert-func-to-spirv
```

This is `@simple_vector_8` from `mlir/test/Conversion/ConvertToSPIRV/func-signature-vector-unroll.mlir` (that test runs a different pass).

## Expected behaviour

A vector of 8 elements needs the `Vector16` capability, which the default target environment does not have. The SPIR-V dialect documentation says that `convertType()` returns a null type in this case, so the function should stay a `func.func`, as it does with `vector<5xi32>`.

The upstream test `@large_vector` in `mlir/test/Conversion/FuncToSPIRV/types-to-spirv.mlir` ("Check that > 4-element vectors are not supported") expects this for `vector<1024xi32>`. With 8 instead of 1024 in that test, the pass writes `spirv.func @large_vector(%arg0: vector<8xi32>)` without an error.

## Actual behaviour

```
simple-vector-8.mlir:2:3: error: 'func.return' op expects parent op 'func.func'
  return %arg0 : vector<8xi32>
  ^
simple-vector-8.mlir:2:3: note: see current operation: "func.return"(%arg0) : (vector<8xi32>) -> ()
```

With `--verify-each=false` the pass succeeds and leaves a `spirv.func` of type `(vector<8xi32>) -> vector<8xi32>` that contains `func.return`.

`vector<16xi32>` fails in the same way, and so does `--convert-scf-to-spirv`. With `Vector16` in the target environment, or with `vector<4xi32>`, the function is converted correctly.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

- Fuzzing campaign summary: https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8 (full list: https://github.com/wildoranges/mlir-bug-reports)
- Deduplication check: searched open and closed `llvm/llvm-project` issues and PRs for `"func.return' op expects parent op 'func.func'" spirv`, `convert-func-to-spirv vector capability Vector16`, `SPIRVTypeConverter convertVectorType capability`, `spirv vector<8 func signature invalid IR`, `convertVectorType Vector16`, `spirv func.func converted func.return not converted` on 2026-12-28; no report of this bug found. #184778 (closed) is about the opposite case, a `return` converted in a function that is not.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary> Click to expand ... </summary>

**From reading the code, checked with the runs above:**

When the capabilities of the vector type are not met, `convertVectorType` converts only the element type and returns a vector of the same length, without checking the requirements of that length again:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/Transforms/SPIRVConversion.cpp#L448-L457

`spirv.func` is created with that signature. `spirv.ReturnValue` has an operand of that type, which the conversion target rejects, so `func.return` is left in place:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/Transforms/SPIRVConversion.cpp#L1898-L1916

The documented behaviour:

https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/docs/Dialects/SPIR-V.md?plain=1#L1208-L1213

**Possible fix direction (not tried):**

Check the capabilities and extensions of the rebuilt vector type and return `nullptr` if they are not met.

</details>
