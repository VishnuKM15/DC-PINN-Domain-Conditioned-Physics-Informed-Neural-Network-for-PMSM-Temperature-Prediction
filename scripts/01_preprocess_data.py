"""
Preprocessing script
Run this on CPU to create processed datasets
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data.preprocessing import PMSMPreprocessor

def main():
    """Run preprocessing"""
    
    # Paths
    csv_path = 'data/raw/Machines_for_EV_Dataset.csv'
    domain_json = 'data/analysis/domain_clusters.json'
    output_dir = 'data/processed'
    
    # Initialize preprocessor
    preprocessor = PMSMPreprocessor(config_path='configs/preprocessing_config.yaml')
    
    # Run preprocessing
    metadata = preprocessor.preprocess_all(
        csv_path=csv_path,
        domain_json_path=domain_json,
        output_dir=output_dir
    )
    
    print("\n" + "="*60)
    print("✅ SUCCESS!")
    print("="*60)
    print("\nProcessed files are ready in: data/processed/")
    print("\nYou can now:")
    print("  1. Transfer data/processed/ to GPU machine")
    print("  2. Start training with scripts/02_train_model.py")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
