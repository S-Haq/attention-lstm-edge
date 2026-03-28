import torch
from torch.utils.data import Dataset, DataLoader, random_split
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelBinarizer
import nlpaug.augmenter.word as naw
from transformers import AutoTokenizer, AutoModel
import spacy
from sklearn.kernel_approximation import RBFSampler

class DualModalDataset(Dataset):
    def __init__(self, df, seq_length=10, tabular_cols=None, text_col='clinical_notes', target_cols=['diabetes', 'hypertension', 'heart_attack'], tabular_aug=True, text_aug=True, mode='train'):
        self.seq_length = seq_length
        self.mode = mode
        self.tabular_aug = tabular_aug
        self.text_aug = text_aug

        # Tabular setup
        if tabular_cols is None:
            tabular_cols = [col for col in df.columns if col not in [text_col] + target_cols + ['time']]
        # Handle categorical
        self.tabular_df = df[tabular_cols].copy()
        self.tabular_df = self.tabular_df.apply(lambda col: pd.to_numeric(col, errors='coerce') if col.dtype == 'object' else col)
        self.tabular_df = self.tabular_df.fillna(self.tabular_df.mean())
        self.tabular_scaler = StandardScaler()
        self.tabular_data = self.tabular_scaler.fit_transform(self.tabular_df.values)

        # Text setup (lazy preproc)
        self.text_raw = df[text_col].tolist() if text_col in df else self._synth_text(df)
        self.text_data = None
        self.tokenizer = None
        self.bert_model = None
        self.nlp = None
        self.aug = None

        # Targets: multi-label
        self.lb = LabelBinarizer()
        self.targets = self.lb.fit_transform(df[target_cols].values)

    def _synth_text(self, df):
        texts = []
        target_cols = ['diabetes', 'hypertension', 'heart_attack']
        for idx, row in df.iterrows():
            conds = [col for col in target_cols if row.get(col, 0) == 1]
            text = f"Patient with {', '.join(conds)} history." if conds else "Healthy patient routine visit."
            texts.append(text)
        return texts

    def _get_text_emb(self, text):
        text = str(text).strip()
        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
            self.bert_model = AutoModel.from_pretrained('bert-base-uncased')
            self.nlp = spacy.load('en_core_web_sm')
            self.aug = naw.SynonymAug() if self.text_aug and self.mode == 'train' else None
        if self.aug and text:
            try:
                text = self.aug.augment([text])[0]
            except:
                pass
        doc = self.nlp(text)
        inputs = self.tokenizer(doc.text, return_tensors='pt', truncation=True, padding=True, max_length=512)
        with torch.no_grad():
            outputs = self.bert_model(**inputs)
        emb = outputs.last_hidden_state.mean(dim=1).detach().numpy()[0]
        return emb

    def __len__(self):
        return max(0, len(self.tabular_data) - self.seq_length + 1)

    def __getitem__(self, idx):
        # Sliding window
        end = min(idx + self.seq_length, len(self.tabular_data))
        tab_seq = self.tabular_data[idx:end]
        text_raw_seq = self.text_raw[idx:end]
        text_embs = [self._get_text_emb(t) for t in text_raw_seq]
        text_seq = np.stack(text_embs)
        label_idx = min(idx + self.seq_length - 1, len(self.targets) - 1)
        labels = self.targets[label_idx]

        actual_len = len(tab_seq)
        if actual_len < self.seq_length:
            pad_len = self.seq_length - actual_len
            tab_dim = self.tabular_data.shape[1]
            pad_tab = np.zeros((pad_len, tab_dim))
            tab_seq = np.vstack((tab_seq, pad_tab))
            pad_text = np.zeros((pad_len, 768))
            text_seq = np.vstack((text_seq, pad_text))

        # Tabular aug (noise/jitter)
        if self.tabular_aug and self.mode == 'train':
            noise = np.random.normal(0, 0.01, tab_seq.shape)
            tab_seq = tab_seq + noise

        return {
            'tab_seq': torch.FloatTensor(tab_seq),
            'text_seq': torch.FloatTensor(text_seq),
            'labels': torch.FloatTensor(labels)
        }

def create_dual_dataloaders(csv_path, seq_length=10, batch_size=32, train_split=0.8):
    df = pd.read_csv(csv_path)
    dataset = DualModalDataset(df, seq_length)

    # Split
    train_size = int(train_split * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, dataset.tabular_scaler

