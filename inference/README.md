# Edge Deployment (Phases 3-6)

## VSCode Local Testing
1. Quantize: `python inference/quantize.py --model_path weights/phase2_lora.pth`
2. Inference: `python inference/infer.py --onnx_path weights/quantized.onnx`
3. Colab train: Upload repo, run cloud_pretrain.py with GPU
4. GitHub: Push/pull repo

No Docker needed (local/VSCode/Colab/GitHub workflow).

## Benchmark
- Full model → INT8 quantized (2-4x speedup)
- ONNXRuntime CPU/GPU
- Ready for mobile (TFLite convert), web (ONNX.js)
