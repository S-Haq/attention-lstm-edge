import torch
from src.model_def import AttentionLSTM
from src.data_pipeline import create_dataloaders
import pandas as pd

# Test data pipeline
train_loader, val_loader, input_dim = create_dataloaders('data/raw/sample_timeseries.csv', seq_length=5)

print(f'Input dim: {input_dim}')
print(f'Train batches: {len(train_loader)}')
print(f'Val batches: {len(val_loader)}')

# Test model
device = torch.device('cpu')
model = AttentionLSTM(input_dim=input_dim, hidden_dim=64, output_dim=1).to(device)
print(f'Model created: {model}')

# Test forward pass
batch_x, batch_y = next(iter(train_loader))
batch_x, batch_y = batch_x.to(device), batch_y.to(device)
out, attn = model(batch_x)
print(f'Sample output shape: {out.shape}, attn shape: {attn.shape}')
print('Local test passed! Data pipeline + model working.')

