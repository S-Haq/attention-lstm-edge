import torch
import onnxruntime as ort
import numpy as np
from src.data_pipeline import DualModalDataset
import argparse
import time

def inference(model_path, data_path, device='cpu', num_runs=100):
    import sys
    sys.path.append('/home/shaq/attention-lstm-edge')
    import pandas as pd
    from torch.utils.data import DataLoader
    from src.data_pipeline import DualModalDataset
    import onnxruntime as ort
    import time
    import torch

    # Load ONNX
    providers = ['CPUExecutionProvider']
    if device == 'gpu':
        providers = ['CUDAExecutionProvider']
    session = ort.InferenceSession(model_path, providers=providers)

    # Data
    df = pd.read_csv(data_path)
    dataset = DualModalDataset(df, seq_length=10, mode='train')
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
    batch = next(iter(dataloader))

    inputs = {
        'tab_seq': batch['tab_seq'].numpy(),
        'text_seq': batch['text_seq'].numpy()
    }

    # Warmup
    for _ in range(5):
        _ = session.run(None, inputs)

    # Benchmark
    start = time.time()
    for _ in range(num_runs):
        outputs = session.run(None, inputs)
    latency = (time.time() - start) / num_runs * 1000  # ms

    logits = torch.from_numpy(outputs[0])
    preds = torch.sigmoid(torch.tensor(logits)).numpy()[0]
    print(f"Predictions: {preds}")
    print(f"Mean latency: {latency:.2f} ms")
    print(f"Provider: {session.get_providers()}")
    
    return preds, latency

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', required=True)
    parser.add_argument('--data_path', default='dataset/synthetic_clinical_data_with_20_factors.csv')
    parser.add_argument('--onnx_path', default='weights/quantized.onnx')
    args = parser.parse_args()
    inference(args.onnx_path, args.data_path)

