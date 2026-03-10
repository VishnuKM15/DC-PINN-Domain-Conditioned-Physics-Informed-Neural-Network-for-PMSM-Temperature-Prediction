"""
Temperature Predictor: Final prediction head
Maps extracted features + domain embedding to temperature prediction
"""

import torch
import torch.nn as nn

class TemperaturePredictor(nn.Module):
    """
    Temperature prediction head
    
    Architecture:
        Input: [batch, feature_dim + domain_embed_dim]
        FC1: [batch, 32] + ReLU + BatchNorm
        FC2: [batch, 16] + ReLU + BatchNorm  
        FC3: [batch, 1] (linear output)
    """
    
    def __init__(self, feature_dim=64, domain_embed_dim=16, 
                 hidden_dims=[32, 16], dropout=0.2):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.domain_embed_dim = domain_embed_dim
        input_dim = feature_dim + domain_embed_dim  # Concatenated
        
        # Build network
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        # Final layer (no activation - regression)
        layers.append(nn.Linear(prev_dim, 1))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, features, domain_embedding):
        """
        Forward pass
        """
        # Concatenate features and domain embedding
        combined = torch.cat([features, domain_embedding], dim=1)
        
        # Predict temperature
        temperature = self.network(combined)
        
        return temperature


# Test function
def test_temperature_predictor():
    """Test the temperature predictor"""
    print("="*60)
    print("TESTING TEMPERATURE PREDICTOR")
    print("="*60)
    
    # Create model
    model = TemperaturePredictor(
        feature_dim=64,
        domain_embed_dim=16,
        hidden_dims=[32, 16],
        dropout=0.2
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel Statistics:")
    print(f"  Total parameters: {total_params:,}")
    
    # Test forward pass
    batch_size = 16
    feature_dim = 64
    domain_embed_dim = 16
    
    # Create dummy inputs
    features = torch.randn(batch_size, feature_dim)
    domain_embedding = torch.randn(batch_size, domain_embed_dim)
    
    # Forward pass (Training Mode)
    model.train()
    temperature = model(features, domain_embedding)
    print(f"\nTraining Mode Output: {temperature.shape}")
    
    # Test with different batch sizes
    # CRITICAL FIX: Switch to eval mode for batch_size=1
    model.eval() 
    print("\nSwitched to EVAL mode for variable batch sizes:")
    
    for bs in [1, 8, 32]:
        feat = torch.randn(bs, feature_dim)
        dom = torch.randn(bs, domain_embed_dim)
        
        with torch.no_grad():
            out = model(feat, dom)
        
        assert out.shape == (bs, 1), f"Failed for batch_size={bs}"
        print(f"  ✓ Batch size {bs}: OK")
    
    print("\n✅ Temperature Predictor test PASSED!")
    print("="*60)
    
    return model


if __name__ == "__main__":
    test_temperature_predictor()