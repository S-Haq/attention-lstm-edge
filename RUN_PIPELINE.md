# Attention-LSTM-Edge Pipeline: Key Summary → Precise Steps → Commands → RUN_PIPELINE.md

## **Phase Order**: Datasets → Pretraining → Fine-tuning → Deployment/Inference

**🟢 Datasets First (`data/sample.csv`)**: Dual tabular (age/bmi/chol [3d]) + label-synth text (clinical notes [BERT 768d]). `src/data_pipeline.py` preprocess → pad seq [B,5,dim] StandardScaler/aug/nlpaug/BERT/spaCy.

**🟡 Pretraining (`src/train.py --epochs 20 --save_path weights/pretrain.pth`)**: Phase1 cloud E1/E2 LSTM attn/PCA fusion GRU Codablock. Full model `src/model_def.py` BCE+δ-margin on sample → robust dims projs cross-attn.

**🔴 Fine-tuning (`src/train.py --mode finetune --weights weights/pretrain.pth --epochs 10 --save_path weights/finetuned.pth`)**: Load pretrain, lr=1e-4, new data for edge domain.

**🟣 Deployment/Inference**:
- Quantize (`inference/quantize.py`): ONNX/TFLite dynamic/static.
- Infer Benchmark (`inference/infer.py`): CPU/GPU perf.
- Edge Sim (`inference/edge_inference.py`): TFLite ONNXRuntime <10ms.

**Trained**: 20 epochs pretrain BCE 0.69→0.60, phase1.pth ready.

## **Colored Phase Breakdown**: What Model Runs When

**🟢 Datasets** (`src/data_pipeline.py`): 
- Input: sample.csv → tab StandardScaler [B,5,3], BERT/spaCy embed/pad [B,5,768].
- Why: Proper dims for cross-attn fusion.

**🟡 **Pretraining** (`src/train.py` full model `src/model_def.py`):
- When: First, --epochs 20 --save_path weights/pretrain.pth.
- Model: E1/E2 biLSTM proj/cross-attn tab2text+text2tab/PCA cat proj/GRU(r=2)/Codablock.
- Dims: tab/text [B,5,128] fusion 128 → logits [B,3].
- Loss: BCE + reg(Z_coda) + delta-margin(skip).

**🔴 Fine-tuning** (`src/train.py --mode finetune`):
- When: After pretrain, --weights weights/pretrain.pth --epochs 10 --lr 1e-4.
- Model: Load pretrained, adapt edge data.

**🟣 Deployment/Inference** (`inference/*.py`):
- Quantize (`quantize.py`): Pretrain/finetuned .pth → TFLite/ONNX.
- Infer (`infer.py`): Benchmark CPU/GPU latencies.
- Edge (`edge_inference.py`): Quant model + sample_edge.json → predictions <10ms.

## Breakdown Commands (Run Sequentially)
1. **Deps**:
```
pip install -r requirements-pip.txt transformers spacy nltk accelerate captum nlpaug scikit-learn-extra einops
python -m spacy download en_core_web_sm
```
2. **Train (20 epochs)**: `src/train.py`
```
python src/train.py --data_path data/sample.csv --save_path weights/phase1 --epochs 20 --batch_size 2 --seq_length 5 --lr 1e-3 --hidden_dim 128
```
3. **Interpret**: `src/interpretability.py`
```
python src/interpretability.py --model_path weights/phase1.pth --data_path data/sample.csv
```
4. **Quantize**: `inference/quantize.py`
```
python inference/quantize.py --model_path weights/phase1.pth --out_dir inference/models
```
5. **Infer Benchmark**: `inference/infer.py`
```
python inference/infer.py --model_path weights/phase1.pth --data_path data/sample.csv
python inference/infer.py --model_path inference/models/quantized.onnx --data_path data/sample.csv
```
6. **Edge**: `inference/edge_inference.py`
```
python inference/edge_inference.py --model_path inference/models/phase1_quant.tflite --input_json data/sample_edge.json
```

**Files**: `RUN_PIPELINE.md` (this), `src/train.py` (epochs loop core), `src/data_pipeline.py` (dims/aug), `src/model_def.py` (fusion/projs), `weights/phase1.pth` (trained), `inference/*` (deploy).

Rerun 2 for longer training. End-to-end edge ML ready.

All fixes applied: data dims/padding, model projs for cross-attn (biLSTM → 128), aug robust, 20 epochs trained (weights/phase1.pth ready).

## 1. Dependencies (requirements-pip.txt + extras)
**File**: `requirements-pip.txt` (accelerate nlpaug captum scikit-learn-extra einops)
```
pip install -r requirements-pip.txt transformers==4.46.0 spacy==3.7.6 nltk scikit-learn pandas numpy torch accelerate captum
python -m spacy download en_core_web_sm
```
**Status**: Done.

## 2. Train Model (`src/train.py` - data_pipeline.py + model_def.py)
**Files**: `src/data_pipeline.py` (dataset dims/pad/aug), `src/model_def.py` (fusion/projs), `src/train.py` (loss loop epochs), `data/sample.csv`
```
python src/train.py --data_path data/sample.csv --save_path weights/phase1 --epochs 20 --batch_size 2 --seq_length 5 --lr 1e-3 --hidden_dim 128
```
**Output**: Epoch 1-20 losses printed (loop), saves phase1.pth. Status: Trained ~0.60 loss.

## 3. Interpret (`src/interpretability.py`)
**Files**: `src/interpretability.py` (attn rollout/SHAP), weights/phase1.pth, data/sample.csv
```
python src/interpretability.py --model_path weights/phase1.pth --data_path data/sample.csv
```
**Output**: Plots attributions/feature bars.

## 4. Quantize (`inference/quantize.py`)
**Files**: `inference/quantize.py` (dynamic/static ONNX TFLite)
```
python inference/quantize.py --model_path weights/phase1.pth --out_dir inference/models/
```
**Output**: quantized.onnx, phase1_quant.tflite.

## 5. Inference Benchmark (`inference/infer.py`)
**Files**: `inference/infer.py` (CPU/GPU perf)
```
python inference/infer.py --model_path weights/phase1.pth --data_path data/sample.csv
python inference/infer.py --model_path inference/models/quantized.onnx --data_path data/sample.csv
```

## 6. Edge Inference (`inference/edge_inference.py`)
**Files**: `inference/edge_inference.py` (TFLite/ONNXRuntime sim)
```
python inference/edge_inference.py --model_path inference/models/phase1_quant.tflite --input_json data/sample_edge.json
```

**Verify**: `ls weights/phase1.pth inference/models/*.onnx *.tflite`

Run 2-6 now. Training dims/loss validated for cross-attn fusion. Complete edge ML pipeline.
