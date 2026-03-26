import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from sklearn.preprocessing import StandardScaler

class TimeSeriesDataset(Dataset):
    def __init__(self, features, targets, seq_length):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)
        self.seq_length = seq_length

    def __len__(self):
        return len(self.features) - self.seq_length

    def __getitem__(self, idx):
        x_seq = self.features[idx : idx + self.seq_length]
        y_label = self.targets[idx + self.seq_length]
        return x_seq, y_label

def create_dataloaders(csv_path, seq_length=10, batch_size=32, train_split=0.8):
    # Load Data (Assumes a 'target' column exists)
    df = pd.read_csv(csv_path)
    y = df['target'].values
    X = df.drop(columns=['target']).values

    # Scale Data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train/Test Split
    split_idx = int(len(X_scaled) * train_split)
    X_train, y_train = X_scaled[:split_idx], y[:split_idx]
    X_test, y_test = X_scaled[split_idx:], y[split_idx:]

    # Create Datasets and Loaders
    train_dataset = TimeSeriesDataset(X_train, y_train, seq_length)
    test_dataset = TimeSeriesDataset(X_test, y_test, seq_length)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, X.shape[1] # Returns loaders and input_dim

