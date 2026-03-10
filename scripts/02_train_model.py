"""
Training Script for DC-PINN Model
Run this on GPU machine
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
from src.models.dc_pinn import DC_PINN
from src.data.datamodule import PMSMDataModule
import yaml
import json
from datetime import datetime

def load_configs():
    with open('configs/model_config.yaml', 'r') as f:
        model_config = yaml.safe_load(f)
    with open('configs/training_config.yaml', 'r') as f:
        train_config = yaml.safe_load(f)
    return model_config, train_config

def create_model(model_config, train_config):
    model = DC_PINN(
        input_dim=model_config['feature_extractor']['input_dim'],
        lstm_hidden=model_config['feature_extractor']['lstm_hidden_dim'],
        feature_dim=model_config['feature_extractor']['feature_dim'],
        domain_embed_dim=model_config['domain_encoder']['embed_dim'],
        lstm_layers=model_config['feature_extractor']['lstm_num_layers'],
        dropout=model_config['feature_extractor']['dropout'],
        attention_heads=model_config['feature_extractor']['attention_heads'],
        lambda_physics=train_config['loss']['lambda_physics'],
        learning_rate=train_config['optimizer']['learning_rate'],
        weight_decay=train_config['optimizer']['weight_decay'],
        scheduler_patience=train_config['scheduler']['patience'],
        scheduler_factor=train_config['scheduler']['factor'],
        min_lr=train_config['scheduler']['min_lr']
    )
    return model

def create_callbacks(train_config):
    # FIX: Simplified filename to prevent creating subdirectories due to slashes
    checkpoint_callback = ModelCheckpoint(
        dirpath='results/models/checkpoints',
        filename='dc_pinn-{epoch:02d}',  # Simple filename
        monitor='val_source/rmse/dataloader_idx_0',
        mode='min',
        save_top_k=3,
        save_last=True,
        verbose=True
    )
    
    early_stop_callback = EarlyStopping(
        monitor='val_source/rmse/dataloader_idx_0',
        patience=train_config['training']['early_stopping_patience'],
        mode='min',
        verbose=True
    )
    
    lr_monitor = LearningRateMonitor(logging_interval='epoch')
    return [checkpoint_callback, early_stop_callback, lr_monitor]

def main():
    torch.set_float32_matmul_precision('medium')
    
    print("="*80)
    print("DC-PINN TRAINING - PMSM TEMPERATURE PREDICTION")
    print("="*80)
    
    try:
        model_config, train_config = load_configs()
    except FileNotFoundError:
        return 1
        
    pl.seed_everything(train_config['seed'], workers=True)
    
    dm = PMSMDataModule(
        data_dir='data/processed',
        batch_size=train_config['training']['batch_size'],
        num_workers=train_config['training']['num_workers']
    )
    dm.setup('fit')
    
    print(f"✅ Data loaded: {len(dm.train_dataset):,} training samples")
    
    model = create_model(model_config, train_config)
    callbacks = create_callbacks(train_config)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    logger = TensorBoardLogger(save_dir='results/logs', name='dc_pinn', version=f'run_{timestamp}')
    
    trainer = pl.Trainer(
        max_epochs=train_config['training']['max_epochs'],
        accelerator='auto',
        devices=1,
        logger=logger,
        callbacks=callbacks,
        gradient_clip_val=train_config['training']['gradient_clip_val'],
        log_every_n_steps=train_config['logging']['log_every_n_steps']
    )
    
    print("\n" + "="*80)
    print("STARTING TRAINING")
    print("="*80)
    
    trainer.fit(model, dm)
    
    print("\n" + "="*80)
    print("✅ TRAINING COMPLETE!")
    print(f"Best model path: {trainer.checkpoint_callback.best_model_path}")

if __name__ == "__main__":
    sys.exit(main())
