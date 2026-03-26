import torch
from torch.utils.data import DataLoader
from src.data_pipeline import get_dataloaders
from src.model_def import AttentionLSTM
from src.evaluate import evaluate_model

def train_model(epochs=50, lr=1e-3):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = AttentionLSTM(input_size=64).to(device)  # Adjust input_size
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.MSELoss()
    
    train_loader, val_loader = get_dataloaders()
    
    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            # Training loop
            pass
    
    torch.save(model.state_dict(), 'weights/model.pth')
    evaluate_model(model, val_loader)

if __name__ == '__main__':
    train_model()

