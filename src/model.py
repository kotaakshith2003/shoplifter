import torch
import torch.nn as nn
import torch.nn.functional as F

class MILModel(nn.Module):
    """
    A simple MIL model for anomaly detection.
    It takes video features and outputs an anomaly score for each segment.
    """
    def __init__(self, input_dim=1280):
        super(MILModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, 512)
        self.fc2 = nn.Linear(512, 32)
        self.fc3 = nn.Linear(32, 1)
        self.dropout = nn.Dropout(0.6)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x shape: (batch, num_segments, input_dim)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.sigmoid(self.fc3(x))
        return x

def mil_loss(y_pred_anomaly, y_pred_normal):
    """
    MIL Ranking Loss:
    Max(0, 1 - max(anomaly_scores) + max(normal_scores))
    """
    max_anomaly = torch.max(y_pred_anomaly, dim=1)[0]
    max_normal = torch.max(y_pred_normal, dim=1)[0]
    
    loss = torch.mean(F.relu(1.0 - max_anomaly + max_normal))
    return loss

if __name__ == "__main__":
    # Example usage
    model = MILModel(input_dim=2048)
    dummy_input = torch.randn(1, 32, 2048) # 1 video, 32 segments
    output = model(dummy_input)
    print(f"Model output shape: {output.shape}") # Should be (1, 32, 1)
