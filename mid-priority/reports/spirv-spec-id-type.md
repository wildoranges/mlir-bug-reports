> **Draft note (delete before filing).** Draft, not filed. F520, mid priority. The maintainers asked to hold mid-priority bugs back until someone commits to triage them ([#16](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/16), [#21](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/21)).
> Mid: the SPIR-V deserializer writes such an op and the text form changes the type of its `spec_id`; the only difference seen is that the module combiner, which only a test pass drives, no longer merges two equal constants. The binary is the same.
> The text was drafted with AI; read it and re-run the commands before filing.

# [fuzzer-found][mlir][spirv] Text round trip changes spec_id from i32 to i64 and affects module deduplication

## LLVM version and environment

- Commit `5905284722f1c8ac00e8a3b0561cf76463b176e9` (2026-12-28)
- Optimized build with assertions, x86_64 Linux

## Reproducer

Save this as `source.mlir`.

```mlir
spirv.module Logical GLSL450 requires #spirv.vce<v1.0, [Shader, Linkage], []> {
  spirv.SpecConstant @sc_relaxed spec_id(3) = 1.0 : f32
}
```

```console
$ mlir-translate --no-implicit-module --serialize-spirv source.mlir | mlir-translate --deserialize-spirv --mlir-print-op-generic
```

The result is `from-binary.mlir`.

```mlir
"spirv.module"() <{addressing_model = #spirv.addressing_model<Logical>, memory_model = #spirv.memory_model<GLSL450>, vce_triple = #spirv.vce<v1.0, [Shader, Linkage], []>}> ({
  "spirv.SpecConstant"() <{default_value = 1.000000e+00 : f32, sym_name = "sc_relaxed"}> {spec_id = 3 : i32} : () -> ()
}) : () -> ()
```

```console
$ mlir-opt from-binary.mlir --no-implicit-module
$ mlir-opt from-binary.mlir --split-input-file | mlir-opt --mlir-print-op-generic
```

To see the effect on a consumer, use a second copy with a different symbol name and save both modules together in `same.mlir`.

```mlir
"spirv.module"() <{addressing_model = #spirv.addressing_model<Logical>, memory_model = #spirv.memory_model<GLSL450>, vce_triple = #spirv.vce<v1.0, [Shader, Linkage], []>}> ({
  "spirv.SpecConstant"() <{default_value = 1.000000e+00 : f32, sym_name = "peer"}> {spec_id = 3 : i32} : () -> ()
}) : () -> ()
"spirv.module"() <{addressing_model = #spirv.addressing_model<Logical>, memory_model = #spirv.memory_model<GLSL450>, vce_triple = #spirv.vce<v1.0, [Shader, Linkage], []>}> ({
  "spirv.SpecConstant"() <{default_value = 1.000000e+00 : f32, sym_name = "sc_relaxed"}> {spec_id = 3 : i32} : () -> ()
}) : () -> ()
```

In `mixed.mlir`, replace only the second module with its default printed form.

```mlir
"spirv.module"() <{addressing_model = #spirv.addressing_model<Logical>, memory_model = #spirv.memory_model<GLSL450>, vce_triple = #spirv.vce<v1.0, [Shader, Linkage], []>}> ({
  "spirv.SpecConstant"() <{default_value = 1.000000e+00 : f32, sym_name = "peer"}> {spec_id = 3 : i32} : () -> ()
}) : () -> ()
spirv.module Logical GLSL450 requires #spirv.vce<v1.0, [Shader, Linkage], []> {
  spirv.SpecConstant @sc_relaxed spec_id(3) = 1.000000e+00 : f32
}
```

```console
$ mlir-opt same.mlir --test-spirv-module-combiner --mlir-print-op-generic
$ mlir-opt mixed.mlir --test-spirv-module-combiner --mlir-print-op-generic
```

## Expected behaviour

Text round trips should preserve the `i32` ID produced by the deserializer. The [module combiner](https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/include/mlir/Dialect/SPIRV/Linking/ModuleCombiner.h#L59-L66) should see the same pair of equivalent constants in both cases.

## Actual behaviour

All commands succeed. The printer emits `spec_id(3)`. The reparsed constant is

```text
    "spirv.SpecConstant"() <{default_value = 1.000000e+00 : f32, sym_name = "sc_relaxed"}> {spec_id = 3 : i64} : () -> ()
```

The combiner keeps only `peer` for the first pair. For the second it keeps both

```text
    "spirv.SpecConstant"() <{default_value = 1.000000e+00 : f32, sym_name = "peer"}> {spec_id = 3 : i32} : () -> ()
    "spirv.SpecConstant"() <{default_value = 1.000000e+00 : f32, sym_name = "sc_relaxed"}> {spec_id = 3 : i64} : () -> ()
```

Serializing the two single-module inputs produces identical binaries. The observed difference concerns MLIR attribute identity and deduplication.

## Your commitment regarding this effort

I am reporting this issue and do not currently plan to submit a fix PR. It is on the mid-priority list of my [MLIR fuzzing campaign](https://discourse.llvm.org/t/seeking-advice-on-reporting-100-mlir-bugs-found-by-an-automated-testing-tool/92920/8) (https://github.com/wildoranges/mlir-bug-reports/tree/main/mid-priority).

## Related issues / fuzzing campaign

On 2026-12-29 I searched llvm/llvm-project issues and PRs for `"spec_id" "i64" spirv`, `"spec_id" "i32" spirv`, `"kSpecIdAttrName" parseAttribute`, `"SpecConstant" "getInt" spirv` and `"spec_id" "ModuleCombiner"`. #248896 covers binary serialization. #225260 and #227669 cover discarded decorations. The latter patch still prints `specID.getInt()`. I found no report of the type change.

## AI Declaration

This bug was found while I was developing an automated MLIR testing tool. AI was used to read the code, to reduce the reproducer, to investigate the cause and to draft this report. The reproducers were run on the reported commit, and the output was copied from those runs.

## Analysis and possible fix (optional)

<details>
<summary>Source and possible fix</summary>

The [deserializer](https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Target/SPIRV/Deserialization/Deserializer.cpp#L323-L335) creates an i32 attribute. The [printer](https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/IR/SPIRVOps.cpp#L2075-L2078) writes only the number. The [parser](https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/IR/SPIRVOps.cpp#L2054-L2060) supplies no type, so the [integer literal defaults to i64](https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/AsmParser/AttributeParser.cpp#L418-L424).

The [combiner](https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/Linking/ModuleCombiner/ModuleCombiner.cpp#L73-L82) includes the typed attribute in its key and [uses that key to deduplicate symbols](https://github.com/llvm/llvm-project/blob/5905284722f1c8ac00e8a3b0561cf76463b176e9/mlir/lib/Dialect/SPIRV/Linking/ModuleCombiner/ModuleCombiner.cpp#L227-L244).

One possible fix is to print the integer attribute with its type when needed, retaining support for old untyped literals. I have not compiled this change.

</details>
