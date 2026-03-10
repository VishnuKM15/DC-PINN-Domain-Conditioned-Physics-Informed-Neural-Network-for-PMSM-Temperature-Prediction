import torch
import torch.nn as nn

class FeatureExtractor(nn.Module):
    """
    Extracts temporal features from PMSM sensor data using BiLSTM
    """
    def __init__(self, input_dim=11, hidden_dim=32, num_layers=2, dropout=0.2):
        super().__init__()
        
        # Save dims for reference
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Output is hidden_dim * 2 because it is Bidirectional
        self.output_dim = hidden_dim * 2
        
    def forward(self, x):
        """
        Args:
            x: [batch, seq_len, input_dim]
        Returns:
            features: [batch, output_dim]
        """
        self.lstm.flatten_parameters() 
        output, (hidden, cell) = self.lstm(x)
        
        # Take the output from the last time step
        features = output[:, -1, :]
        
        return features
