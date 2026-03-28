import torch
import sys
sys.path.append('/home/shaq/attention-lstm-edge')
from src.model_def import DualFusionModel
import pickle
import torch.quantization
import onnxruntime as ort
import numpy as np
import tf2onnx
from src.data_pipeline import create_dual_dataloaders

class EdgeInference:
    def __init__(self, model_pth, scaler_pkl=None):
        # Load scaler
        if scaler_pkl:
            with open(scaler_pkl, 'rb') as f:
                self.scaler = pickle.load(f)
        else:
            _, _, self.scaler = create_dual_dataloaders('dataset/synthetic_clinical_data_with_20_factors.csv')

        tab_dim = self.scaler.n_features_in_
        self.model = DualFusionModel(tab_dim, 768, 128)
        self.model.load_state_dict(torch.load(model_pth))
        self.model.eval()

        # Quantize for edge
        self.model.qconfig = torch.quantization.get_default_qconfig('qnnpack')
        self.model_prepared = torch.quantization.prepare(self.model, inplace=False)
        dummy_tab = torch.randn(1, 10, tab_dim)
        dummy_text = torch.randn(1, 10, 768)
        self.model_prepared(dummy_tab, dummy_text)
        self.model_int8 = torch.quantization.convert(self.model_prepared, inplace=False)

    def infer(self, tabular_data, text_data):
        # Preprocess
        tab_scaled = self.scaler.transform(tabular_data.reshape(1, -1)).reshape(1, 1, -1).repeat(1, 10, 1)
        text_emb = np.random.randn(1, 10, 768)  # Placeholder, use BERT
        tab_t = torch.FloatTensor(tab_scaled)
        text_t = torch.FloatTensor(text_emb)

        with torch.no_grad():
            logits, _, _ = self.model_int8(tab_t, text_t)
        probs = torch.sigmoid(logits).numpy()[0]
        return probs  # [diabetes, hypertension, heart_attack]

    def export_tflite(self, output_path):
        # TorchScript -> TFLite via ONNX
        dummy_tab = torch.randn(1, 10, self.model.tab_lstm.input_size)
        dummy_text = torch.randn(1, 10, 768)
        torch.onnx.export(self.model_int8, (dummy_tab, dummy_text), output_path.replace('.tflite', '.onnx'), opset_version=17)
        print(f'ONNX for TFLite: {output_path.replace(".tflite", ".onnx")}')
        print('Convert: onnx-tf -> TFLite manually')

if __name__ == '__main__':
    edge = EdgeInference('weights/phase1.pth')
    dummy_tab = np.random.randn(30)  # 30 tabular features
    probs = edge.infer(dummy_tab, '')
    print('Edge probs:', probs)
    edge.export_tflite('weights/edge_model.tflite')

