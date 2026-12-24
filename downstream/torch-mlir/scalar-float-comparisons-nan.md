> **Draft note (delete before filing).** For llvm/torch-mlir, not llvm-project. F289. Not filed.
> A silently wrong result of a complete compilation (ONNX to IREE), without a NaN in the input. Against it: three CHECK lines of `test/Conversion/TorchToArith/basic.mlir` contain the present predicates; two boxes with zero area are needed; the ONNX specification does not define the IoU of such boxes; no real program was found. PR #4696 names the same cause for flipped boxes, so cite it.
> The text was drafted with AI; read it and re-run the commands before filing.

# [TorchToArith] Scalar float comparisons use unordered predicates, so a comparison with NaN is true (NonMaxSuppression drops a box)

`convert-torch-to-arith` lowers these ops to predicates that are true if an operand is NaN. In PyTorch they are false.

| op | predicate | PyTorch 2.16, first operand NaN |
|---|---|---|
| `aten.eq.float` | `ueq` | False |
| `aten.ge.float`, `aten.ge.float_int` | `uge` | False |
| `aten.gt.float`, `aten.gt.float_int` | `ugt` | False |

`aten.ne.float_int` uses `une`, which is right.

```mlir
func.func @gt(%a: !torch.float, %b: !torch.float) -> !torch.bool {
  %0 = torch.aten.gt.float %a, %b : !torch.float, !torch.float -> !torch.bool
  return %0 : !torch.bool
}
```

```console
$ torch-mlir-opt --pass-pipeline='builtin.module(func.func(convert-torch-to-arith))' gt.mlir
...
    %2 = arith.cmpf ugt, %1, %0 : f64
```

I also compiled `ge.float`, `ge.float_int` and `gt.float_int` and called them with NaN and 2: all three return true. `eq.float` I only lowered.

## Where it matters

The decomposition of `torchvision.nms` compares the IoU with the threshold by `aten.gt.float`. The IoU of two boxes with zero area is 0/0, wherever they are, so one of them suppresses the other. The input has no NaN.

`nms.mlir` is `@test_nonmaxsuppression_none_score_threshold` of `test/Conversion/TorchOnnxToTorch/simple_ops_g_to_p.mlir`, unmodified:

```mlir
func.func @test_nonmaxsuppression_none_score_threshold(%arg0: !torch.vtensor<[1,6,4],f32>, %arg1: !torch.vtensor<[1,1,6],f32>, %arg2: !torch.vtensor<[1],si64>, %arg3: !torch.vtensor<[1],f32>) -> !torch.vtensor<[3,3],si64> attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 21 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  %none = torch.constant.none
  %0 = torch.operator "onnx.NonMaxSuppression"(%arg0, %arg1, %arg2, %arg3, %none) : (!torch.vtensor<[1,6,4],f32>, !torch.vtensor<[1,1,6],f32>, !torch.vtensor<[1],si64>, !torch.vtensor<[1],f32>, !torch.none) -> !torch.vtensor<[3,3],si64>
  return %0 : !torch.vtensor<[3,3],si64>
}
```

```console
$ iree-compile --iree-input-type=onnx --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=generic nms.mlir -o nms.vmfb
$ iree-run-module --device=local-sync --module=nms.vmfb --function=test_nonmaxsuppression_none_score_threshold \
    --input=1x6x4xf32='[[20 0 20 0][0 0.1 1 1.1][0 -0.1 1 0.9][30 5 30 5][0 10.1 1 11.1][0 100 1 101]]' \
    --input='1x1x6xf32=0.9 0.75 0.6 0.95 0.5 0.3' --input=1xi64=3 --input=1xf32=0.5
```

The boxes 0 and 3 have zero area. The boxes that are kept (at most 3):

| | boxes 0 and 3 with zero area | all boxes with an area (0 is `[0 0 1 1]`, 3 is `[0 10 1 11]`) |
|---|---|---|
| IREE | 3, **1, 4** | 3, 0, 5 |
| `torchvision.ops.nms` 0.30, first 3 | 3, 0, 1 | 3, 0, 5 |
| ONNX reference implementation, 1.17.0 | 3, 0, 1 | 3, 0, 5 |

The documentation of torchvision asks for `x1 < x2` and `y1 < y2`. The ONNX operator has no such rule, and its specification does not say what the IoU is then.

## Version

torch-mlir `9a0121c40073` (2026-12-10) with assertions, x86_64 Linux; the file is the same on `main` @ `b594cac295e1` (2026-12-17), which I did not build. For the execution, IREE `d7527a5cff72` (2026-12-11), whose copy of torch-mlir has the same predicates.

## Related

- #4696 (merged) had the same symptom for boxes with flipped coordinates. The message of its first commit names the cause: "yielding 0/0=nan for IOU. The `nan > iou_threshold` comparison uses UGT (unordered GT), which returns true for nan, causing false suppression." The merged version normalizes the coordinates instead. That does not help boxes with zero area.
- #2575 (merged) changed the comparisons of tensors from unordered to ordered predicates.
- #4926 and PR #4949 (both open) are about unordered comparisons in `aten.clamp`.
- Searched open and closed issues and PRs for `aten.gt.float`, `aten.ge.float`, `aten.eq.float`, `TorchToArith nan`, `cmpf ugt`, `nms nan` and `NonMaxSuppression` on 2026-12-23; no report of this found.

## Possible fix

Use `OEQ`, `OGE` and `OGT` in `lib/Conversion/TorchToArith/TorchToArith.cpp`, and change the three CHECK lines. I did not try it.

I found this by reading the code, at a place that an AI step of my automated MLIR testing tool had pointed to. AI was used to investigate it and to draft this report. I ran the commands above and reviewed the text myself.
