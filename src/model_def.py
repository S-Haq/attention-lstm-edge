import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.kernel_approximation import RBFSampler
import einops
from torch import einsum

class DualFusionModel(nn.Module):
    def __init__(self, tab_dim, text_dim=768, hidden_dim=256, num_classes=3, r=2, dropout=0.2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.r = r

        # E1: Tabular LSTM
        self.tab_lstm = nn.LSTM(tab_dim, hidden_dim, batch_first=True, bidirectional=True, dropout=dropout)
        
        # E2: Text BERT-LSTM (frozen BERT + LSTM)
        self.text_bert = None  # Loaded in data_pipeline, passed or loaded here if needed
        self.text_lstm = nn.LSTM(768, hidden_dim//2, batch_first=True, bidirectional=True, dropout=dropout)

        self.tab_proj = nn.Linear(2 * hidden_dim, hidden_dim)
        self.text_proj = nn.Linear(hidden_dim, hidden_dim)

        # Cross-modal Attention (bidirectional QKV)
        self.cross_attn_tab2text = nn.MultiheadAttention(hidden_dim, num_heads=8, batch_first=True)
        self.cross_attn_text2tab = nn.MultiheadAttention(hidden_dim, num_heads=8, batch_first=True)

        # Gated Fusion
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim*2, hidden_dim),
            nn.Sigmoid()
        )

        # Learnable PCA projection (GPU/edge friendly replacement for KPCA)
        self.pca_proj_tab = nn.Linear(hidden_dim, hidden_dim//4)
        self.pca_proj_text = nn.Linear(hidden_dim, hidden_dim//4)
        self.comp_proj = nn.Linear(hidden_dim + hidden_dim//2, hidden_dim)

        # Recurrent Fusion Blocks (r=2 GRUs)
        self.recurrent_blocks = nn.ModuleList([
            nn.GRU(hidden_dim, hidden_dim, batch_first=True) for _ in range(r)
        ])

        # Gaussian Noise
        self.noise = nn.Parameter(torch.zeros(1))

        # Codablock + Skip Logits (contrastive + classification)
        self.coda_proj = nn.Linear(hidden_dim, hidden_dim//2)
        self.logits = nn.Linear(hidden_dim, num_classes)
        self.skip_logits = nn.Linear(hidden_dim*2, num_classes)  # Concat fusion+skip

        self.dropout = nn.Dropout(dropout)

    def forward(self, tab_seq, text_seq):
        B, T, _ = tab_seq.shape

        # E1: Tabular LSTM -> Z_tab (B, T, 2*hidden)
        Z_tab, _ = self.tab_lstm(tab_seq)
        Z_tab = self.tab_proj(Z_tab)
        
        # E2: Text LSTM -> Z_text (assume text_seq already BERT embedded)
        Z_text, _ = self.text_lstm(text_seq)
        Z_text = self.text_proj(Z_text)

        # Cross-modal Attn
        Z_tab_att, _ = self.cross_attn_tab2text(Z_tab, Z_text, Z_text)  # Tab queries text KV
        Z_text_att, _ = self.cross_attn_text2tab(Z_text, Z_tab, Z_tab)  # Text queries tab KV
        Z_cross = self.dropout(Z_tab_att + Z_text_att)  # (B, T, hidden)

        # Learnable PCA proj (replacement for KPCA)
        Z_tab_pca = self.pca_proj_tab(Z_tab.mean(1))
        Z_text_pca = self.pca_proj_text(Z_text.mean(1))
        Z_pca = torch.cat([Z_tab_pca, Z_text_pca], dim=-1)

        # Composite Z = Attn + PCA
        Z_cross_pooled = Z_cross.mean(1)
        Z_comp = torch.cat([Z_cross_pooled, Z_pca], dim=-1)  # Global avg pool
        Z_comp = self.comp_proj(Z_comp)

        # Gaussian Noise
        Z_noisy = Z_comp + torch.randn_like(Z_comp) * self.noise

        # Recurrent Fusion (r=2)
        Z_rec = Z_noisy.unsqueeze(1)  # Fake seq dim=1
        for gru in self.recurrent_blocks:
            Z_rec, _ = gru(Z_rec)
        Z_fused = Z_rec.squeeze(1)

        # Codablock projection
        Z_coda = F.normalize(self.coda_proj(Z_fused), dim=-1)

        # Main logits
        logits = self.logits(Z_fused)

        # Skip logits (concat fused + noisy)
        skip_in = torch.cat([Z_fused, Z_noisy], dim=-1)
        skip_logits = self.skip_logits(skip_in)

        return logits, Z_coda, skip_logits  # For BCE, contrastive L_Z, δ margin

