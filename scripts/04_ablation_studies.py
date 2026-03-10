"""Ablation Studies - Show what each component contributes"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import torch
import pytorch_lightning as pl
from src.models.dc_pinn import DC_PINN
from src.data.datamodule import PMSMDataModule
import yaml
import json

def train_ablation(name, lambda_physics, use_domain_encoding=True, max_epochs=15):
    """Train one ablation variant"""
    print(f"\n{'='*80}")
    print(f"TRAINING ABLATION: {name}")
    print(f"{'='*80}")
    
    with open('configs/model_config.yaml', 'r') as f:
        model_config = yaml.safe_load(f)
    with open('configs/training_config.yaml', 'r') as f:
        train_config = yaml.safe_load(f)
    
    torch.set_float32_matmul_precision('medium')
    
    model = DC_PINN(
        input_dim=model_config['feature_extractor']['input_dim'],
        lstm_hidden=model_config['feature_extractor']['lstm_hidden_dim'],
        feature_dim=model_config['feature_extractor']['feature_dim'],
        domain_embed_dim=model_config['domain_encoder']['embed_dim'] if use_domain_encoding else 0,
        lstm_layers=model_config['feature_extractor']['lstm_num_layers'],
        dropout=model_config['feature_extractor']['dropout'],
        attention_heads=model_config['feature_extractor']['attention_heads'],
        lambda_physics=lambda_physics,
        learning_rate=train_config['optimizer']['learning_rate'],
        weight_decay=train_config['optimizer']['weight_decay']
    )
    
    dm = PMSMDataModule(
        data_dir='data/processed',
        batch_size=2048,
        num_workers=8
    )
    dm.setup('fit')
    dm.setup('test')
    
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator='auto',
        devices=1,
        enable_progress_bar=True,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False
    )
    
    trainer.fit(model, dm)
    
    # FIX: Merge results from both dataloaders
    metrics_list = trainer.test(model, dm)
    metrics = {}
    if metrics_list:
        for m in metrics_list:
            metrics.update(m)
    
    return metrics

def run_ablations():
    results = {}
    
    # 1. Full model
    results['Full Model (DC-PINN)'] = train_ablation('Full Model', lambda_physics=0.15, use_domain_encoding=True)
    
    # 2. No physics loss
    results['No Physics Loss'] = train_ablation('No Physics Loss', lambda_physics=0.0, use_domain_encoding=True)
    
    # 3. No domain encoding
    results['No Domain Encoding'] = train_ablation('No Domain Encoding', lambda_physics=0.15, use_domain_encoding=False)
    
    # 4. Vanilla BiLSTM
    results['Vanilla BiLSTM'] = train_ablation('Vanilla BiLSTM', lambda_physics=0.0, use_domain_encoding=False)
    
    with open('results/ablation_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print("\n" + "="*80)
    print("ABLATION STUDY RESULTS (Normalized RMSE)")
    print("="*80)
    
    print(f"\n{'Model Variant':<30} {'Source RMSE':>12} {'Target RMSE':>12} {'Gap':>8}")
    print("-" * 65)
    
    for name, metrics in results.items():
        src_rmse = metrics.get('test_source/rmse/dataloader_idx_0', 0)
        # Check both potential keys for target
        tgt_rmse = metrics.get('test_target/rmse/dataloader_idx_1', 0)
        if tgt_rmse == 0:
             tgt_rmse = metrics.get('test_target/rmse', 0)
             
        gap = abs(tgt_rmse - src_rmse)
        
        print(f"{name:<30} {src_rmse:>12.4f} {tgt_rmse:>12.4f} {gap:>8.4f}")
    
    print("\n✅ Ablation study complete.")

if __name__ == "__main__":
    run_ablations()
