import torch
from src.model_def import AttentionLSTM

def run_inference(input_data):
    model = AttentionLSTM(input_size=64)
    model.load_state_dict(torch.load('weights/model_quantized.pth'))
    model.eval()
    with torch.no_grad():
        output = model(input_data)
    return output

