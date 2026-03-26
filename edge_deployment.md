# Edge Deployment Guide - Tiny Model Pipeline

## Complex Cloud Pre-training (Colab)
1. Upload LARGE dataset to Google Drive/MyDrive/large_dataset.csv
2. Run cloud_runner_fixed.ipynb Cell 4 with:
   ```
   --data_path /content/drive/MyDrive/large_dataset.csv
   --save_path /content/drive/MyDrive/weights/complex_pretrained.pth
   --epochs 100 --batch_size 256
   ```
3. Download complex_pretrained.pth to local `weights/`.

## Tiny Edge Fine-tuning (Local)
```
python src/train.py --mode finetune --data_path data/raw/edge_small.csv \
  --weights weights/complex_pretrained.pth --save_path weights/tiny_edge_model.pth \
  --epochs 20 --batch_size 16 --learning_rate 1e-4
```

## Edge Optimization (Quantization)
```
python src/optimize.py --model weights/tiny_edge_model.pth --output weights/edge_quantized.pth
```

## Edge Inference (Real-time)
```
# Test with sample
python inference/edge_inference.py

# Production (streaming sensor data)
python inference/edge_inference.py --model weights/edge_quantized.pth --data 1.0 2.0 3.0 1.1 2.1 3.1 1.2 2.2 3.2 1.3 2.3 3.3 1.4 2.4 3.4
```

**Separation Achieved**:
- **Complex**: Colab GPU (large data, long epochs, big batches).
- **Tiny**: Local CPU (small edge data, quantization, real-time inference).

Ready for production edge deployment!
