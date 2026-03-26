import torch
import argparse
import numpy as np
from src.model_def import AttentionLSTM

def load_model(model_path, input_dim=3, hidden_dim=64):
    device = torch.device('cpu')  # Edge: CPU only
    model = AttentionLSTM(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=1)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model, device

def preprocess_edge_data(data, seq_length=5):
    # Edge data: real-time sensor readings as numpy array [seq_length, features]
    data_tensor = torch.tensor(data, dtype=torch.float32).unsqueeze(0)  # [1, seq_length, features]
    return data_tensor

def run_inference(model, data, device):
    data_tensor = preprocess_edge_data(data)
    data_tensor = data_tensor.to(device)
    with torch.no_grad():
        prediction, attention_weights = model(data_tensor)
    return prediction.item(), attention_weights.squeeze().cpu().numpy()

if __name__ == '__main__':
    parser = argparse.ArgumentParser('Edge Inference')
    parser.add_argument('--model', type=str, default='weights/edge_model.pth', help='Fine-tuned edge model')
    parser.add_argument('--data', type=float, nargs='+', help='Sequence: feature1 feature2 feature3 ... for seq_length steps')
    args = parser.parse_args()
    
    # Example usage for testing
    if not args.data:
        print("Example edge sensor data (5 timesteps x 3 features):")
        test_data = np.array([
            [1.0, 2.0, 3.0],
            [1.1, 2.1, 3.1],
            [1.2, 2.2, 3.2],
            [1.3, 2.3, 3.3],
            [1.4, 2.4, 3.4]
        ])
    else:
        seq_length = 5
        test_data = np.array(args.data).reshape(seq_length, -1)
    
    model, device = load_model(args.model)
    pred, attn = run_inference(model, test_data, device)
    
    print(f"Edge Prediction: {pred:.4f}")
    print(f"Attention Weights: {attn}")

