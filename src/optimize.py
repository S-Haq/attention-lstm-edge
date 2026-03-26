import torch
from src.model_def import AttentionLSTM

def quantize_model(model_path='weights/model.pth'):
    model = AttentionLSTM(...).load_state_dict(torch.load(model_path))
    quantized_model = torch.quantization.quantize_dynamic(model, {nn.LSTM, nn.Linear}, dtype=torch.qint8)
    torch.save(quantized_model.state_dict(), 'weights/model_quantized.pth')

