import torch
import torch.nn as nn
import torch.nn.functional as F

class AttentionLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.2):
        super(AttentionLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        
        # LSTM Layer (batch_first=True -> input shape: [batch, seq_len, features])
        self.lstm = nn.LSTM(
            input_size=input_dim, 
            hidden_size=hidden_dim, 
            num_layers=num_layers, 
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Attention Mechanism: assigns a weight to each time-step
        self.attention_linear = nn.Linear(hidden_dim, 1)
        
        # Final prediction layer
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # 1. Pass through LSTM
        lstm_out, _ = self.lstm(x) # shape: (batch_size, seq_length, hidden_dim)
        
        # 2. Calculate Attention Scores
        attn_scores = self.attention_linear(lstm_out) # shape: (batch_size, seq_length, 1)
        attn_weights = F.softmax(attn_scores, dim=1)  # Normalize across sequence
        
        # 3. Apply Attention Weights to LSTM outputs
        weighted_out = lstm_out * attn_weights
        context_vector = torch.sum(weighted_out, dim=1) # shape: (batch_size, hidden_dim)
        
        # 4. Final Prediction
        context_vector = self.dropout(context_vector)
        output = self.fc(context_vector)
        
        # Return weights for interpretability (Phase 5)
        return output, attn_weights

