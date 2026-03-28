import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import argparse
import os
from accelerate import Accelerator
import sys
sys.path.append('/home/shaq/attention-lstm-edge')
from src.model_def import DualFusionModel
from src.data_pipeline import create_dual_dataloaders

def delta_margin_loss(logits, skip_logits, labels, delta=0.5, alpha=0.1):
    """δ margin loss between main and skip logits"""
    main_loss = F.binary_cross_entropy_with_logits(logits, labels)
    skip_loss = F.binary_cross_entropy_with_logits(skip_logits, labels)
    margin_loss = F.relu(torch.abs(main_loss - skip_loss) - delta).mean()
    return main_loss + alpha * margin_loss

def train_model(args):
    accelerator = Accelerator()

    # Load Data (dual modal)
    train_loader, val_loader, scaler = create_dual_dataloaders(
        args.data_path, seq_length=args.seq_length, batch_size=args.batch_size
    )

    # Model (tab_dim from scaler, text_dim=768 BERT)
    model = DualFusionModel(tab_dim=scaler.n_features_in_, text_dim=768, hidden_dim=args.hidden_dim, num_classes=3).to(accelerator.device)

    if args.weights:
        model.load_state_dict(torch.load(args.weights, map_location=accelerator.device))
        print(f"Loaded weights: {args.weights}")

    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    model, train_loader, val_loader, optimizer = accelerator.prepare(model, train_loader, val_loader, optimizer)

    # Losses
    reg_weight = 0.01  # L_Z regularization strength

    for epoch in range(args.epochs):
        model.train()
        train_loss, reg_loss, delta_loss = 0, 0, 0
        
        for batch in train_loader:
            tab_seq = batch['tab_seq'].float()
            text_seq = batch['text_seq'].float()
            labels = batch['labels'].float()

            optimizer.zero_grad()
            logits, Z_coda, skip_logits = model(tab_seq, text_seq)

            # L_Z reg (L2 norm on Z_coda)
            Z_norm = F.normalize(Z_coda, dim=-1)
            reg = torch.norm(Z_coda, p=2, dim=-1).mean()

            # δ margin
            total_loss = delta_margin_loss(logits, skip_logits, labels)

            loss = total_loss + reg_weight * reg
            accelerator.backward(loss)
            optimizer.step()

            train_loss += total_loss.item()
            reg_loss += reg.item()
            delta_loss += total_loss.item()

        scheduler.step()
        print(f"Epoch {epoch+1}/{args.epochs} | BCE: {train_loss/len(train_loader):.4f} | Reg: {reg_loss/len(train_loader):.4f} | Delta: {delta_loss/len(train_loader):.4f}")

    # Save
    unwrapped_model = accelerator.unwrap_model(model)
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    accelerator.save_state(args.save_path)
    torch.save(unwrapped_model.state_dict(), args.save_path + '.pth')
    print(f"Model saved: {args.save_path}.pth")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, choices=['pretrain', 'finetune'], default='pretrain')
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--save_path', type=str, required=True)
    parser.add_argument('--weights', type=str, default=None)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--seq_length', type=int, default=10)
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    args = parser.parse_args()
    train_model(args)

