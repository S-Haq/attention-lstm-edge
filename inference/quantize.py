nimport torch
import torch.quantization
from src.model_def import DualFusionModel
import argparse
import os

def quantize_model(model_path, output_path):
    import sys
    sys.path.append('..')
    from src.data_pipeline import create_dual_dataloaders
    from src.model_def import DualFusionModel
    import pickle
    import torch.quantization
    import numpy as np

    # Calibrate tab_dim
    _, _, scaler = create_dual_dataloaders('dataset/synthetic_clinical_data_with_20_factors.csv', batch_size=1)
    tab_dim = scaler.n_features_in_

    model = DualFusionModel(tab_dim, text_dim=768, hidden_dim=128)
    model.load_state_dict(torch.load(model_path))
    model.eval()

    model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
    model_prepared = torch.quantization.prepare(model, inplace=False)

    # Dummy inputs for export/calibration
    dummy_tab = torch.randn(1, 10, tab_dim)
    dummy_text = torch.randn(1, 10, 768)

    # Calibrate (static quant example)
    model_prepared(dummy_tab, dummy_text)
    model_int8 = torch.quantization.convert(model_prepared, inplace=False)

    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(model_int8.state_dict(), output_path)

    # ONNX export
    torch.onnx.export(
        model_int8,
        (dummy_tab, dummy_text),
        output_path.replace('.pth', '.onnx'),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=['tab_seq', 'text_seq'],
        output_names=['logits', 'z_coda', 'skip_logits']
    )
    print(f"Quantized: {output_path}")
    print(f"ONNX: {output_path.replace('.pth', '.onnx')}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', required=True)
    parser.add_argument('--output_path', default='weights/quantized.pth')
    args = parser.parse_args()
    quantize_model(args.model_path, args.output_path)

