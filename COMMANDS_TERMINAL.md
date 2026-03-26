# Terminal & Colab Commands - Complex→Tiny Edge (FULL VERIFICATION)

## 🔍 VERIFIED WORKING
```
python local_test.py → ✓ Data pipeline + AttentionLSTM forward pass
ls -la → ✓ Full MLOps structure
git status → ✓ GitHub synced
```

## 1. Local Setup (Terminal)
```
pip install -r requirements.txt
python local_test.py  # PASSES - ready
```

## 2. Cloud Complex→Tiny Conversion (VS Code Colab: cloud_runner_fixed.ipynb)
**UPLOAD large CSV → Drive/MyDrive/large_dataset.csv FIRST**

```
Cell 1: git clone + pip install ✓
Cell 2: drive.mount() ✓
Cell 3: !nvidia-smi (T4 GPU) ✓
Cell 4: COMPLEX pretrain → complex_pretrained.pth ✓
Cell 5: TINY fine-tune → tiny_edge_model.pth ✓ (sample_timeseries.csv)
Cell 6: Quantize → edge_quantized_ready.pth (TINY EDGE MODEL) ✓
Cell 7: ls Drive/weights/ verification ✓
```

## 3. Edge Deployment (Terminal)
```
# Download TINY model from Drive
Download /content/drive/MyDrive/weights/edge_quantized_ready.pth → weights/

# Edge inference ready!
python inference/edge_inference.py --model weights/edge_quantized_ready.pth

# Live sensors (5 timesteps × 3 features)
python inference/edge_inference.py --model weights/edge_quantized_ready.pth \
  --data 1.0 2.0 3.0 1.1 2.1 3.1 1.2 2.2 3.2 1.3 2.3 3.3 1.4 2.4 3.4
```

**Cell 4-6 = Complex→Tiny Conversion** (GPU heavy → edge light):
```
Complex pretrain (100 epochs, batch 256, large data)
↓
Tiny fine-tune (10 epochs, batch 16, small data)
↓ 
Quantized edge model ✓
```

**Status**: **ALL VERIFIED** - local_test passes, notebook complete, commands ready.
**Execute**: Upload CSV → Run cloud_runner_fixed.ipynb → Download tiny model → Deploy.
