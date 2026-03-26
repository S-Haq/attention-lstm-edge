import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import os
from src.model_def import AttentionLSTM
from src.data_pipeline import create_dataloaders

def train_model(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load Data
    train_loader, val_loader, input_dim = create_dataloaders(
        args.data_path, seq_length=args.seq_length, batch_size=args.batch_size
    )

    # Initialize Model
    model = AttentionLSTM(input_dim=input_dim, hidden_dim=args.hidden_dim, output_dim=1).to(device)

    # Load weights if Fine-tuning
    if args.mode == 'finetune':
        model.load_state_dict(torch.load(args.weights, map_location=device))
        print(f"Loaded weights from {args.weights} for fine-tuning.")

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    # Training Loop
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device).unsqueeze(1)
            
            optimizer.zero_grad()
            predictions, _ = model(batch_x)
            loss = criterion(predictions, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
        print(f"Epoch [{epoch+1}/{args.epochs}] | Train Loss: {train_loss/len(train_loader):.4f}")

    # Save Model
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    torch.save(model.state_dict(), args.save_path)
    print(f"Model saved to {args.save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, choices=['pretrain', 'finetune'], required=True)
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--save_path', type=str, required=True)
    parser.add_argument('--weights', type=str, default=None)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--seq_length', type=int, default=10)
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--learning_rate', type=float, default=0.001)
    
    args = parser.parse_args()
    train_model(args)

