import torch
import torch.nn as nn
import torchvision.models as models

class ResNetLSTMCTEPredictor(nn.Module):
    def __init__(self, sequence_length=10, lstm_hidden_dim=256, num_lstm_layers=2, pretrained=True):
        super(ResNetLSTMCTEPredictor, self).__init__()
        
        self.sequence_length = sequence_length
        self.lstm_hidden_dim = lstm_hidden_dim
        
        # 1. Feature Extractor: ResNet backbone
        # Using weights=ResNet18_Weights.DEFAULT if torchvision >= 0.13
        if hasattr(models, "ResNet18_Weights"):
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            resnet = models.resnet18(weights=weights)
        else:
            resnet = models.resnet18(pretrained=pretrained)
            
        # Extract the feature dimension out of the original fully connected layer
        self.spatial_feature_dim = resnet.fc.in_features
        
        # Remove the classification head, keep everything up to the global pool
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
        
        # Freeze backbone weights if you only want to train the LSTM/Regression head
        # for param in self.feature_extractor.parameters():
        #     param.requires_grad = False

        # 2. Temporal Sequence Processor: LSTM
        self.lstm = nn.LSTM(
            input_size=self.spatial_feature_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=num_lstm_layers,
            batch_first=True,  # Input shape: (batch, seq, features)
            dropout=0.2 if num_lstm_layers > 1 else 0.0
        )
        
        # 3. Regression Head
        self.regressor = nn.Sequential(
            nn.Linear(lstm_hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)  # Linear activation for continuous scalar output (CTE)
        )

    def forward(self, x):
        # Expected input shape: (Batch_Size, Seq_Len, Channels, Height, Width)
        batch_size, seq_len, c, h, w = x.size()
        assert seq_len == self.sequence_length, f"Expected sequence length {self.sequence_length}, got {seq_len}"

        # Collapse batch and sequence dimensions to run through ResNet in parallel
        # New shape: (Batch_Size * Seq_Len, Channels, Height, Width)
        x_reshaped = x.view(batch_size * seq_len, c, h, w)
        
        # Extract spatial features: (Batch_Size * Seq_Len, spatial_feature_dim, 1, 1)
        spatial_features = self.feature_extractor(x_reshaped)
        
        # Flatten features to 1D vector per frame: (Batch_Size * Seq_Len, spatial_feature_dim)
        spatial_features = spatial_features.view(batch_size * seq_len, -1)
        
        # Restore temporal sequence dimension
        # New shape: (Batch_Size, Seq_Len, spatial_feature_dim)
        lstm_input = spatial_features.view(batch_size, seq_len, self.spatial_feature_dim)
        
        # Pass sequence into the LSTM
        # out shape: (Batch_Size, Seq_Len, lstm_hidden_dim)
        lstm_out, (h_n, c_n) = self.lstm(lstm_input)
        
        # Extract the hidden state of the absolute last time-step (Many-to-One)
        # last_time_step shape: (Batch_Size, lstm_hidden_dim)
        last_time_step = lstm_out[:, -1, :]
        
        # Map hidden state directly to the scalar CTE prediction
        # Output shape: (Batch_Size, 1)
        predicted_cte = self.regressor(last_time_step)
        
        return predicted_cte

# --- Quick Shape Validation Check ---
if __name__ == "__main__":
    # Settings
    B, S, C, H, W = 4, 10, 3, 224, 224 # Batch size 4, 10-frame clip, RGB 224x224
    
    # Initialize model
    model = ResNetLSTMCTEPredictor(sequence_length=S, pretrained=False)
    
    # Generate dummy tensor simulating image batches
    dummy_video_tensor = torch.randn(B, S, C, H, W)
    
    # Forward Pass
    output = model(dummy_video_tensor)
    print(f"Input Video Tensor Shape:  {dummy_video_tensor.shape}")
    print(f"Output CTE Prediction Shape: {output.shape}") # Should be torch.Size([4, 1])
    # Check if CUDA is available
    print(f"CUDA available? {torch.cuda.is_available()}")

    # Optional: Set your device dynamically based on availability
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

