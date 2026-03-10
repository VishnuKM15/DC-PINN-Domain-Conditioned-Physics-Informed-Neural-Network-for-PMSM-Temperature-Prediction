"""
Physics Loss: Enforces thermodynamic constraints
Based on motor heat generation and dissipation models
"""

import torch
import torch.nn as nn
from .motor_parameters import *

class PhysicsLoss(nn.Module):
    """
    Physics-informed loss based on motor thermal dynamics
    
    Enforces: dT/dt = (Q_gen - Q_out) / C_th
    
    Where:
        Q_gen = Copper losses + Iron losses + Mechanical losses
        Q_out = Natural convection + Forced convection (cooling)
        C_th = Thermal capacitance
    """
    
    def __init__(self):
        super().__init__()
        
        # Store parameters as tensors for GPU compatibility
        self.R_s = ELECTRICAL['stator_resistance']
        self.alpha_cu = THERMAL['copper_temp_coeff']
        self.T_ref = LOSS_COEFFICIENTS['reference_temp']
        
        self.k_h = LOSS_COEFFICIENTS['hysteresis_coeff']
        self.k_e = LOSS_COEFFICIENTS['eddy_current_coeff']
        self.B = LOSS_COEFFICIENTS['flux_density']
        
        self.k_friction = LOSS_COEFFICIENTS['friction_coeff']
        
        self.h_nat = HEAT_TRANSFER['natural_convection']
        self.h_cool = HEAT_TRANSFER['forced_convection']
        self.A = HEAT_TRANSFER['surface_area']
        
        self.C_th = THERMAL['pm_thermal_capacitance']
        self.dt = SAMPLING['time_step']
        self.pole_pairs = MOTOR_SPECS['pole_pairs']
        
    def compute_copper_loss(self, i_d, i_q, T_winding):
        """
        Copper loss: Joule heating in stator windings
        
        P_copper = 1.5 * R_s * (i_d² + i_q²) * [1 + α(T - T_ref)]
        
        Args:
            i_d: d-axis current [batch]
            i_q: q-axis current [batch]
            T_winding: Stator winding temperature [batch]
            
        Returns:
            P_copper: Copper losses [batch]
        """
        # Current magnitude squared
        I_sq = i_d**2 + i_q**2
        
        # Temperature-dependent resistance
        # R(T) = R_0 * [1 + α(T - T_ref)]
        temp_factor = 1.0 + self.alpha_cu * (T_winding - self.T_ref)
        
        # Three-phase conversion factor: 1.5
        P_copper = 1.5 * self.R_s * I_sq * temp_factor
        
        return P_copper
    
    def compute_iron_loss(self, motor_speed):
        """
        Iron loss: Hysteresis + Eddy currents in stator core
        
        P_iron = k_h * f * B² + k_e * f² * B²
        
        where f = pole_pairs * speed / 60 (electrical frequency in Hz)
        
        Args:
            motor_speed: Motor speed in RPM [batch]
            
        Returns:
            P_iron: Iron losses [batch]
        """
        # Electrical frequency (Hz)
        f = (self.pole_pairs * torch.abs(motor_speed)) / 60.0
        
        # Hysteresis loss
        P_hyst = self.k_h * f * (self.B ** 2)
        
        # Eddy current loss
        P_eddy = self.k_e * (f ** 2) * (self.B ** 2)
        
        P_iron = P_hyst + P_eddy
        
        return P_iron
    
    def compute_mechanical_loss(self, motor_speed):
        """
        Mechanical loss: Friction and windage
        
        P_mech = k_friction * ω²
        
        where ω = motor_speed * 2π/60 (angular velocity in rad/s)
        
        Args:
            motor_speed: Motor speed in RPM [batch]
            
        Returns:
            P_mech: Mechanical losses [batch]
        """
        # Convert RPM to rad/s
        omega = motor_speed * 2.0 * CONSTANTS['pi'] / 60.0
        
        # Friction loss proportional to ω²
        P_mech = self.k_friction * (omega ** 2)
        
        return P_mech
    
    def compute_heat_dissipation(self, T_pm, T_ambient, T_coolant):
        """
        Heat dissipation: Natural + Forced convection
        
        Q_out = h_nat * A * (T_pm - T_amb) + h_cool * A * (T_pm - T_coolant)
        
        Args:
            T_pm: PM temperature [batch]
            T_ambient: Ambient temperature [batch]
            T_coolant: Coolant temperature [batch]
            
        Returns:
            Q_out: Heat dissipated [batch]
        """
        # Natural convection to ambient
        Q_nat = self.h_nat * self.A * (T_pm - T_ambient)
        
        # Forced convection to coolant
        Q_cool = self.h_cool * self.A * (T_pm - T_coolant)
        
        # Total dissipation (clamp to positive)
        Q_out = torch.clamp(Q_nat + Q_cool, min=0.0)
        
        return Q_out
    
    def forward(self, inputs, T_pred, T_prev):
        """
        Compute physics loss
        
        Args:
            inputs: Input features [batch, seq_len, n_features]
                   Features: [u_d, u_q, i_d, i_q, motor_speed, torque, 
                             ambient, coolant, stator_winding, stator_tooth, stator_yoke]
            T_pred: Predicted PM temperature [batch, 1]
            T_prev: Previous actual PM temperature [batch] (from sequence)
            
        Returns:
            loss: Physics violation loss (MSE of temperature rate)
        """
        # Extract relevant features from LAST timestep
        # Shape: [batch, n_features]
        last_step = inputs[:, -1, :]
        
        # Feature indices (based on preprocessing order)
        i_d = last_step[:, 2]           # i_d
        i_q = last_step[:, 3]           # i_q
        motor_speed = last_step[:, 4]   # motor_speed
        ambient = last_step[:, 6]       # ambient
        coolant = last_step[:, 7]       # coolant
        stator_winding = last_step[:, 8]  # stator_winding
        
        # Squeeze T_pred to [batch]
        T_pred_squeezed = T_pred.squeeze(1)
        
        # Compute heat generation
        P_copper = self.compute_copper_loss(i_d, i_q, stator_winding)
        P_iron = self.compute_iron_loss(motor_speed)
        P_mech = self.compute_mechanical_loss(motor_speed)
        
        Q_gen = P_copper + P_iron + P_mech
        
        # Compute heat dissipation
        Q_out = self.compute_heat_dissipation(T_pred_squeezed, ambient, coolant)
        
        # Physics-based temperature rate
        # dT/dt_physics = (Q_gen - Q_out) / C_th
        dT_dt_physics = (Q_gen - Q_out) / self.C_th
        
        # Model-predicted temperature rate
        # dT/dt_model = (T_pred - T_prev) / Δt
        dT_dt_model = (T_pred_squeezed - T_prev) / self.dt
        
        # Physics loss: MSE between model rate and physics rate
        loss = nn.functional.mse_loss(dT_dt_model, dT_dt_physics)
        
        return loss


# Test function
def test_physics_loss():
    """Test physics loss computation"""
    print("="*60)
    print("TESTING PHYSICS LOSS")
    print("="*60)
    
    # Create physics loss module
    physics_loss = PhysicsLoss()
    
    print("\nPhysics Loss Parameters:")
    print(f"  Stator resistance: {physics_loss.R_s} Ω")
    print(f"  Thermal capacitance: {physics_loss.C_th} J/K")
    print(f"  Time step: {physics_loss.dt} s")
    print(f"  Surface area: {physics_loss.A} m²")
    
    # Create dummy inputs
    batch_size = 16
    seq_len = 100
    n_features = 11
    
    # Realistic input values
    inputs = torch.zeros(batch_size, seq_len, n_features)
    inputs[:, :, 2] = -50.0      # i_d (A)
    inputs[:, :, 3] = 100.0      # i_q (A)
    inputs[:, :, 4] = 2000.0     # motor_speed (RPM)
    inputs[:, :, 6] = 25.0       # ambient (°C)
    inputs[:, :, 7] = 30.0       # coolant (°C)
    inputs[:, :, 8] = 60.0       # stator_winding (°C)
    
    T_pred = torch.full((batch_size, 1), 65.0)  # Predicted PM temp
    T_prev = torch.full((batch_size,), 64.0)    # Previous PM temp
    
    print(f"\nInput shapes:")
    print(f"  inputs: {inputs.shape}")
    print(f"  T_pred: {T_pred.shape}")
    print(f"  T_prev: {T_prev.shape}")
    
    # Forward pass
    loss = physics_loss(inputs, T_pred, T_prev)
    
    print(f"\nPhysics Loss: {loss.item():.6f}")
    print(f"  (This is MSE of temperature rate error)")
    
    # Verify loss is scalar
    assert loss.shape == torch.Size([]), "Loss should be scalar!"
    
    # Verify loss is non-negative
    assert loss.item() >= 0, "Loss should be non-negative!"
    
    print("\n✅ Physics Loss test PASSED!")
    print("="*60)
    
    return physics_loss


if __name__ == "__main__":
    test_physics_loss()
