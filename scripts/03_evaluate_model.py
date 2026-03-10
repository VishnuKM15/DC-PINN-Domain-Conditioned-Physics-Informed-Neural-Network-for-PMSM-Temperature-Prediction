"""
Evaluation Script - Test both domains
Calculates Real-World Metrics (RMSE, MAE in °C)
Saves raw predictions for visualization
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import torch
import numpy as np
import pickle
import json
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
from src.models.dc_pinn import DC_PINN
from src.data.datamodule import PMSMDataModule

def load_scaler():
    """Load scaler for denormalization"""
    with open('data/processed/scalers.pkl', 'rb') as f:
        scalers = pickle.load(f)
    return scalers['target_scaler']

def denormalize(y_norm, scaler):
    """Convert normalized to real temperature"""
    return scaler.inverse_transform(y_norm.reshape(-1, 1)).flatten()

def compute_metrics(y_true, y_pred):
    """Compute evaluation metrics"""
    mse = np.mean((y_true - y_pred)**2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-6))) * 100
    
    return {
        'rmse': float(rmse),
        'mae': float(mae),
        'mape': float(mape),
        'max_error': float(np.abs(y_true - y_pred).max())
    }

def evaluate_model(checkpoint_path):
    print("="*80)
    print("MODEL EVALUATION")
    print("="*80)
    
    # Load model
    print(f"\nLoading model from: {checkpoint_path}")
    model = DC_PINN.load_from_checkpoint(checkpoint_path)
    model.eval()
    model.freeze()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    scaler = load_scaler()
    dm = PMSMDataModule(data_dir='data/processed', batch_size=512, num_workers=4)
    dm.setup('test')
    
    results = {}
    raw_predictions = {}
    
    test_loaders = dm.test_dataloader()
    domains = [('source', test_loaders[0]), ('target', test_loaders[1])]
    
    for domain_idx, (domain_name, loader) in enumerate(domains):
        print(f"\nEvaluating {domain_name.upper()}...")
        
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for batch in loader:
                x = batch['x'].to(device)
                y = batch['y']
                domain_id = torch.full((x.size(0),), domain_idx, dtype=torch.long, device=device)
                
                y_pred = model(x, domain_id).cpu().squeeze().numpy()
                all_preds.append(y_pred)
                all_targets.append(y.numpy())
        
        y_pred_norm = np.concatenate(all_preds)
        y_true_norm = np.concatenate(all_targets)
        
        y_pred_real = denormalize(y_pred_norm, scaler)
        y_true_real = denormalize(y_true_norm, scaler)
        
        # Save raw data for plotting
        raw_predictions[f'{domain_name}_true'] = y_true_real
        raw_predictions[f'{domain_name}_pred'] = y_pred_real
        
        metrics = compute_metrics(y_true_real, y_pred_real)
        results[domain_name] = metrics
        
        print(f"  RMSE: {metrics['rmse']:.2f}°C")
        print(f"  MAE:  {metrics['mae']:.2f}°C")

    # Save raw predictions pickle
    with open('results/predictions.pkl', 'wb') as f:
        pickle.dump(raw_predictions, f)
    print("\n✅ Saved raw predictions to: results/predictions.pkl")
    
    # Save Metrics
    with open('results/evaluation_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("✅ Saved metrics to: results/evaluation_results.json")

if __name__ == "__main__":
    checkpoint_dir = Path('results/models/checkpoints')
    checkpoints = list(checkpoint_dir.glob('*.ckpt'))
    if not checkpoints:
        print("❌ No checkpoints found!")
        sys.exit(1)
    
    best_ckpt = max(checkpoints, key=lambda p: p.stat().st_mtime)
    evaluate_model(str(best_ckpt))
