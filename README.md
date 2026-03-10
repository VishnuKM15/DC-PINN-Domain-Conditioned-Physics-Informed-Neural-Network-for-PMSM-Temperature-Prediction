# DC-PINN: Domain-Conditioned Physics-Informed Neural Network for PMSM Temperature Prediction

Robust permanent magnet temperature estimation in electric vehicle PMSMs under operational domain shift using physics-informed deep learning with learned domain conditioning.

## Overview

Standard data-driven thermal models trained on steady-state dynamometer data degrade significantly when deployed under dynamic real-world drive cycles. DC-PINN addresses this by combining two mechanisms:

1. **Learned Domain Embeddings**: A trainable embedding layer conditions the prediction on the operational regime, enabling the model to adapt between steady-state and dynamic profiles.
2. **Physics Loss**: A parallel thermodynamic constraint enforces heat generation (copper, iron, mechanical losses) and dissipation equations, penalizing physically impossible temperature trajectories.

The model is trained and evaluated on the [Paderborn University PMSM Dataset](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature), partitioned into source (steady-state) and target (dynamic) domains using K-means clustering.

## Results

| Metric | Source Domain | Target Domain |
|--------|:------------:|:-------------:|
| RMSE | 6.75 C | 9.55 C |
| MAE | 5.33 C | 7.67 C |
| R squared | 0.882 | 0.788 |

Cross-domain degradation: 2.80 C RMSE gap.

## Architecture

- **Feature Extractor**: 3-layer Bidirectional LSTM (256 hidden units, dropout 0.3)
- **Domain Encoder**: Learned embedding layer mapping domain ID to a 32-dimensional vector
- **Temperature Predictor**: MLP with layers 544, 64, 32, 1 (BatchNorm + ReLU + Dropout)
- **Physics Head**: Enforces lumped thermal model (copper + iron + mechanical losses, natural + forced convection)
- **Loss**: L_total = L_data (MSE, source only) + 0.15 * L_physics (both domains)

Input: 100 timestep windows (50 seconds at 2 Hz) with 11 features from the motor control unit.

## Project Structure

```
dc-pinn-pmsm/
|
|-- configs/
|   |-- model_config.yaml           # Architecture parameters
|   |-- training_config.yaml        # Training hyperparameters
|   |-- physics_params.yaml         # Motor physical parameters
|   |-- preprocessing_config.yaml   # Data preprocessing settings
|
|-- src/
|   |-- models/
|   |   |-- dc_pinn.py              # Main DC-PINN model (PyTorch Lightning)
|   |   |-- feature_extractor.py    # BiLSTM feature extractor
|   |   |-- domain_encoder.py       # Learned domain embeddings
|   |   |-- temperature_predictor.py # MLP prediction head
|   |-- physics/
|   |   |-- physics_loss.py         # Thermodynamic constraint loss
|   |   |-- motor_parameters.py     # Motor physical constants
|   |-- data/
|   |   |-- preprocessing.py        # K-means domain split and windowing
|   |   |-- datamodule.py           # PyTorch Lightning data module
|
|-- scripts/
|   |-- 00_verify_setup.py          # Verify environment
|   |-- 01_preprocess_data.py       # Download and preprocess data
|   |-- 02_train_model.py           # Train DC-PINN
|   |-- 03_evaluate_model.py        # Evaluate on test sets
|   |-- 04_ablation_studies.py      # Run ablation experiments
|
|-- notebooks/
|   |-- 01_dataset_exploration.ipynb
|   |-- 02_domain_identification.ipynb
|
|-- data/
|   |-- analysis/                   # Domain clustering metadata
|   |-- processed/metadata.json     # Preprocessing configuration
|
|-- requirements.txt
|-- README.md
```

## Setup and Usage

### Prerequisites

- Python 3.10+
- CUDA-compatible GPU (recommended)

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/dc-pinn-pmsm.git
cd dc-pinn-pmsm
pip install -r requirements.txt
```

### Dataset

The [Paderborn University PMSM dataset](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature) contains 1.33 million samples recorded at 2 Hz across 69 operational profiles from a 52 kW PMSM on a dynamometer test bench. The dataset is downloaded automatically during preprocessing.

**11 Input Features**: u_d, u_q, i_d, i_q, motor_speed, torque, ambient temperature, coolant temperature, stator winding temperature, stator tooth temperature, stator yoke temperature.

**Target**: Permanent magnet temperature.

## Authors

- **Vishnu K. Mahesh**, Department of Electrical and Electronics Engineering, Amrita School of Engineering, Coimbatore, Amrita Vishwa Vidyapeetham
- **Prof. Umashankar Subramaniam** (Guide), Department of Electrical and Electronics Engineering, Amrita School of Engineering, Coimbatore, Amrita Vishwa Vidyapeetham

## Acknowledgments

We thank the Laboratory for Electrical Drives and Actuators at Paderborn University for releasing the PMSM thermal dataset.

## References

1. W. Kirchgassner, O. Wallscheid, and J. Bocker, "Estimating Electric Motor Temperatures With Deep Residual Machine Learning," IEEE Trans. Power Electron., vol. 36, no. 7, pp. 7480-7488, 2021.
2. M. Raissi, P. Perdikaris, and G. E. Karniadakis, "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations," J. Comput. Phys., vol. 378, pp. 686-707, 2019.
3. Paderborn University PMSM Dataset: https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature

## License

This project is for academic and research purposes.
