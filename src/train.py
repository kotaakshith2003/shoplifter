import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import os
import glob
from model import MILModel, mil_loss

class VideoFeatureDataset(Dataset):
    def __init__(self, features_dir):
        self.shoplifting_files = glob.glob(os.path.join(features_dir, "shoplifting", "*.npy"))
        self.normal_files = glob.glob(os.path.join(features_dir, "normal", "*.npy"))
        
        # We pair one anomaly and one normal for the Ranking Loss
        self.num_pairs = min(len(self.shoplifting_files), len(self.normal_files))

    def __len__(self):
        return self.num_pairs

    def __getitem__(self, idx):
        # Load features
        anomaly_feat = np.load(self.shoplifting_files[idx])
        normal_feat = np.load(self.normal_files[idx])
        
        # Convert to tensors
        return torch.FloatTensor(anomaly_feat), torch.FloatTensor(normal_feat)

def train(features_dir, model_save_path, epochs=100):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = VideoFeatureDataset(features_dir)
    
    if len(dataset) == 0:
        print("Error: No feature pairs found for training.")
        return

    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)

    model = MILModel(input_dim=1280).to(device)
    optimizer = optim.Adagrad(model.parameters(), lr=0.001, weight_decay=0.00005)

    print(f"Starting training with {len(dataset)} pairs for {epochs} epochs on {device}...")
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        for anomaly_batch, normal_batch in dataloader:
            anomaly_batch = anomaly_batch.to(device)
            normal_batch = normal_batch.to(device)

            optimizer.zero_grad()
            
            # Forward pass
            anomaly_scores = model(anomaly_batch)
            normal_scores = model(normal_batch)
            
            # MIL Ranking Loss
            loss = mil_loss(anomaly_scores, normal_scores)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {total_loss/len(dataloader):.4f}")

    # Save the weights
    torch.save(model.state_dict(), model_save_path)
    print(f"Training complete. Model saved to {model_save_path}")

if __name__ == "__main__":
    FEATURES_DIR = r"d:\shoplift\data\features"
    MODEL_PATH = r"d:\shoplift\models\shoplifting_model.pth"
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    
    # Check if features exist before training
    if os.path.exists(FEATURES_DIR):
        train(FEATURES_DIR, MODEL_PATH)
    else:
        print("Error: Features directory not found. Please run src/preprocess.py and src/features.py first.")
