import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import argparse
import os
from accelerate import Accelerator, init_trackers
from accelerate.utils import set_seed
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from .model_def import DualFusionModel
from .data_pipeline import DualModalDataset
import wandb

def delta_margin_loss(logits, skip_logits, labels, delta=0.5, alpha=0.1):
    main_loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)
    skip_loss = nn.functional.binary_cross_entropy_with_logits(skip_logits, labels)
    margin_loss = torch.relu(torch.abs(main_loss - skip_loss) - delta).mean()
    return main_loss + alpha * margin_loss

def main(args):
    accelerator = Accelerator(gradient_accumulation_steps=args.gradient_accum_steps)
    set_seed(args.seed)

    # Logging
    if accelerator.is_main_process:
        init_trackers("wandb")
        wandb.init(project="attention-lstm-edge", config=args)

    # Data (use datasets or local; here augmented synthetic for demo)
    dataset = DualModalDataset(
        pd.read_csv(args.data_path), 
        seq_length=args.seq_length, 
        mode='train' if accelerator.is_main_process else 'val'
    )
    train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    # Model with LoRA for efficient fine-tune
    model = DualFusionModel(tab_dim=dataset.tabular_scaler.n_features_in_, text_dim=768, 
                           hidden_dim=args.hidden_dim, num_classes=3)
    
    lora_config = LoraConfig(
        r=16, lora_alpha=32, target_modules=["tab_lstm", "text_lstm", "coda_proj"], 
        lora_dropout=0.1
    )
    model = get_peft_model(model, lora_config)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model, train_loader, optimizer = accelerator.prepare(model, train_loader, optimizer)

    # Tiny multihead decoder for testing (Phase 2 fine-tune head)
    decoder = nn.MultiheadAttention(args.hidden_dim, num_heads=8, batch_first=True).to(accelerator.device)

    model.train()
    for epoch in range(args.epochs):
        total_loss = 0
        for step, batch in enumerate(train_loader):
            with accelerator.accumulate(model):
                tab_seq, text_seq, labels = batch['tab_seq'], batch['text_seq'], batch['labels']
                
                logits, Z_coda, skip_logits = model(tab_seq.float(), text_seq.float())
                
                # BPTT: Truncated backprop with tiny decoder test
                Z_decoded, attn_w = decoder(Z_coda.unsqueeze(1), Z_coda.unsqueeze(1), Z_coda.unsqueeze(1))
                
                bce_loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)
                delta_loss = delta_margin_loss(logits, skip_logits, labels)
                total_loss_step = bce_loss + 0.01 * delta_loss
                
                accelerator.backward(total_loss_step)
                optimizer.step()
                optimizer.zero_grad()

            total_loss += total_loss_step.item()

        if accelerator.is_main_process:
            wandb.log({"epoch": epoch, "loss": total_loss / len(train_loader)})

    # Save LoRA + full model
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        accelerator.save_state(os.path.dirname(args.save_path))
        torch.save(model.state_dict(), args.save_path)
        wandb.save(args.save_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, required=True, default='dataset/synthetic_clinical_data_with_20_factors.csv')
    parser.add_argument('--save_path', type=str, default='weights/phase2_lora.pth')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--seq_length', type=int, default=10)
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--gradient_accum_steps', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    main(args)

