"""
Motor Physical Parameters
Based on Paderborn PMSM specifications and automotive literature
"""

# Motor specifications
MOTOR_SPECS = {
    'rated_power': 52000,        # W (52 kW)
    'max_speed': 6000,           # RPM
    'max_torque': 260,           # Nm
    'pole_pairs': 4,
    'cooling': 'liquid'
}

# Electrical parameters
ELECTRICAL = {
    'stator_resistance': 0.047,   # Ohm per phase
    'd_axis_inductance': 0.00037, # H (0.37 mH)
    'q_axis_inductance': 0.00055, # H (0.55 mH)
    'dc_link_voltage': 400,       # V
    'peak_current': 200           # A
}

# Thermal parameters
THERMAL = {
    # Permanent Magnet (rotor)
    'pm_mass': 0.8,                    # kg
    'pm_specific_heat': 420,           # J/(kg·K)
    'pm_thermal_capacitance': 336,     # J/K (mass × cp)
    'pm_thermal_resistance': 0.60,     # K/W
    
    # Copper (windings)
    'copper_mass': 3.5,                # kg
    'copper_specific_heat': 385,       # J/(kg·K)
    'copper_temp_coeff': 0.00393,      # per °C
    
    # Iron (core)
    'iron_mass': 12.0,                 # kg
    'iron_specific_heat': 460          # J/(kg·K)
}

# Heat transfer
HEAT_TRANSFER = {
    'natural_convection': 25,      # W/(m²·K)
    'forced_convection': 500,      # W/(m²·K) - liquid cooling
    'surface_area': 0.12           # m² (rotor surface)
}

# Loss coefficients
LOSS_COEFFICIENTS = {
    # Iron losses
    'hysteresis_coeff': 100,       # W/(T²·Hz)
    'eddy_current_coeff': 0.5,     # W/(T²·Hz²)
    'flux_density': 0.8,           # T (approximate)
    
    # Mechanical losses
    'friction_coeff': 0.001,       # Friction coefficient
    
    # Temperature reference
    'reference_temp': 20           # °C
}

# Sampling
SAMPLING = {
    'sampling_rate': 2,            # Hz
    'time_step': 0.5,              # seconds (1/sampling_rate)
    'window_size': 100             # samples (50 seconds)
}

# Physical constants
CONSTANTS = {
    'pi': 3.14159265359
}
