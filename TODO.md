# Attention-LSTM-Edge Detailed TODO (Training Ready)

## Current Progress
- [x] Dependencies installing (pip -r requirements-pip.txt, transformers, spacy running)
- [x] src/data_pipeline.py fixed: lengths aligned, __len__ fixed, lazy BERT/spaCy/aug, label-aware synth, padding in getitem
- [x] src/train.py fixed: F import, loss duplicate removed, reg to L2 norm
- [x] data/sample.csv created
- weights/ dir created
- model_def.py verified: DualFusionModel ready (tab_dim dynamic, text 768)

## Pending
## Step 3: Test DataLoader
- [ ] Run test dataloader once deps done (BERT download ~440MB first time)
- [ ] Verify shapes [seq, tab_dim=3], [seq,768], labels [3]

## Step 4: Training Phase 1
- [ ] `python src/train.py --data_path data/sample.csv --save_path weights/phase1 --epochs 3 --batch_size 2 --seq_length 5`
- [ ] Check losses decreasing, weights/phase1.pth saved

## Step 5: Interpretability
- [ ] python src/interpretability.py --model_path weights/phase1.pth --data_path data/sample.csv

## Step 6: Edge Deployment
- [x] inference/quantize.py etc ready

Task near complete: data/train fixed, deps installing, ready for training demo.
