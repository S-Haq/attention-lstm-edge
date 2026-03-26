# Complete Deployment Guide - Attention LSTM Edge MLOps Pipeline

## Phase 3 Step-by-Step (Colab + Drive + Local)

### 1. Connect VS Code to Colab GPU
```
1. VS Code: Ctrl+Shift+P
2. Type "Colab: Sign in" → Enter → Browser opens → Google login → Allow
3. Success notification bottom-right
4. Ctrl+Shift+P → "Colab: Connect to Colab" → Select T4 GPU runtime
5. Bottom-right shows "Colab: Connected (T4 GPU)"
```

### 2. Open & Run cloud_runner_fixed.ipynb
```
1. Open cloud_runner_fixed.ipynb
2. Top-right kernel selector → Google Colab
3. Run Cell 1: Clones repo, pip install (5-10 min)
4. Run Cell 2: Drive mount → Click link → Copy code → Paste
5. Run Cell 3: !nvidia-smi → Confirms GPU
6. Upload your large CSV to MyDrive/massive_dataset.csv
7. Run Cell 4: Pre-trains 100 epochs → Saves heavy_pretrained_model.pth to Drive/weights/
8. Run Cell 5: Git push any fixes
9. Ctrl+Shift+P → "Colab: Disconnect"
```

### 3. Local Edge Fine-tuning & Tiny Deployment
```
# Download model from Drive to local
cp /path/to/Drive/weights/heavy_pretrained_model.pth weights/

# Test inference
python inference/edge_inference.py

# Fine-tune on edge data
python src/train.py --mode finetune --data_path data/raw/edge_data.csv --weights weights/heavy_pretrained_model.pth --save_path weights/edge_model.pth --epochs 20 --batch_size 16 --learning_rate 1e-4

# Optimize for edge (quantization)
python src/optimize.py
```

### 4. Final Local Inference Check
```
python local_test.py  # Tests pipeline
# Ready for edge device deployment!
```

**Status**: All code/files ready. Follow VS Code manual steps above for Colab connection/drive. Local test passed. Complex cloud training → edge inference pipeline complete.
