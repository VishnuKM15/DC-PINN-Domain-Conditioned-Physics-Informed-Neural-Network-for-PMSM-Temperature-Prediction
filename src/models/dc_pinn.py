"""
Domain-Conditioned Physics-Informed Neural Network (DC-PINN)
"""
import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from .feature_extractor import FeatureExtractor
from .domain_encoder import DomainEncoder
from .temperature_predictor import TemperaturePredictor
from ..physics.physics_loss import PhysicsLoss

class DC_PINN(pl.LightningModule):
    def __init__(
        self,
        input_dim=11,
        lstm_hidden=128,
        feature_dim=64,
        domain_embed_dim=16,
        lstm_layers=2,
        dropout=0.3,
        attention_heads=4,
        lambda_physics=0.1,
        learning_rate=1e-3,
        weight_decay=1e-4,
        scheduler_patience=10,
        scheduler_factor=0.5,
        min_lr=1e-5
    ):
        super().__init__()
        self.save_hyperparameters()
        
        self.feature_extractor = FeatureExtractor(
            input_dim=input_dim,
            hidden_dim=lstm_hidden,
            num_layers=lstm_layers,
            dropout=dropout
        )
        
        self.domain_encoder = DomainEncoder(
            num_domains=2,
            embed_dim=domain_embed_dim
        )
        
        self.temperature_predictor = TemperaturePredictor(
            feature_dim=self.feature_extractor.output_dim,
            domain_embed_dim=domain_embed_dim,
            hidden_dims=[64, 32],
            dropout=dropout
        )
        
        self.physics_loss_fn = PhysicsLoss()
        self.lambda_physics = lambda_physics
        
    def forward(self, x, domain_id):
        features = self.feature_extractor(x)
        domain_embedding = self.domain_encoder(domain_id)
        T_pred = self.temperature_predictor(features, domain_embedding)
        return T_pred
    
    def compute_losses(self, batch, batch_idx, prefix='train'):
        x_src = batch['x_source']
        y_src = batch['y_source']
        y_prev_src = batch['y_prev_source']
        
        x_tgt = batch['x_target']
        y_prev_tgt = batch['y_prev_target']
        
        batch_size = x_src.size(0)
        
        domain_id_src = torch.zeros(batch_size, dtype=torch.long, device=self.device)
        domain_id_tgt = torch.ones(batch_size, dtype=torch.long, device=self.device)
        
        T_pred_src = self(x_src, domain_id_src)
        T_pred_tgt = self(x_tgt, domain_id_tgt)
        
        loss_data = nn.functional.mse_loss(T_pred_src.squeeze(), y_src)
        
        loss_physics_src = self.physics_loss_fn(x_src, T_pred_src, y_prev_src)
        loss_physics_tgt = self.physics_loss_fn(x_tgt, T_pred_tgt, y_prev_tgt)
        loss_physics = 0.5 * (loss_physics_src + loss_physics_tgt)
        
        loss_total = loss_data + self.lambda_physics * loss_physics
        
        self.log(f'{prefix}/loss_total', loss_total, prog_bar=True, sync_dist=True)
        self.log(f'{prefix}/loss_data', loss_data, sync_dist=True)
        self.log(f'{prefix}/loss_physics', loss_physics, sync_dist=True)
        self.log(f'{prefix}/rmse_source', torch.sqrt(loss_data), prog_bar=True, sync_dist=True)
        
        return {'loss': loss_total}
    
    def training_step(self, batch, batch_idx):
        return self.compute_losses(batch, batch_idx, prefix='train')['loss']
    
    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        prefix = 'val_source' if dataloader_idx == 0 else 'val_target'
        
        x, y = batch['x'], batch['y']
        domain_id = torch.zeros(x.size(0), dtype=torch.long, device=self.device) if dataloader_idx == 0 else torch.ones(x.size(0), dtype=torch.long, device=self.device)
        
        y_pred = self(x, domain_id)
        loss = nn.functional.mse_loss(y_pred.squeeze(), y)
        
        self.log(f'{prefix}/loss', loss, prog_bar=True, sync_dist=True)
        self.log(f'{prefix}/rmse', torch.sqrt(loss), prog_bar=True, sync_dist=True)
        return loss

    # NEW: Test step added for Ablation Studies
    def test_step(self, batch, batch_idx, dataloader_idx=0):
        prefix = 'test_source' if dataloader_idx == 0 else 'test_target'
        
        if dataloader_idx == 0:
            x, y = batch['x'], batch['y']
            domain_id = torch.zeros(x.size(0), dtype=torch.long, device=self.device)
        else:
            x, y = batch['x'], batch['y']
            domain_id = torch.ones(x.size(0), dtype=torch.long, device=self.device)
        
        y_pred = self(x, domain_id)
        loss = nn.functional.mse_loss(y_pred.squeeze(), y)
        rmse = torch.sqrt(loss)
        
        self.log(f'{prefix}/loss', loss, sync_dist=True)
        self.log(f'{prefix}/rmse', rmse, sync_dist=True)
        return loss
    
    def configure_optimizers(self):
        lr = float(self.hparams.learning_rate)
        wd = float(self.hparams.weight_decay)
        min_lr = float(self.hparams.min_lr)
        
        optimizer = AdamW(self.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.999))
        
        scheduler = ReduceLROnPlateau(
            optimizer, mode='min', factor=self.hparams.scheduler_factor,
            patience=self.hparams.scheduler_patience, min_lr=min_lr
        )
        
        return {'optimizer': optimizer, 'lr_scheduler': {'scheduler': scheduler, 'monitor': 'val_source/loss/dataloader_idx_0', 'interval': 'epoch', 'frequency': 1}}
