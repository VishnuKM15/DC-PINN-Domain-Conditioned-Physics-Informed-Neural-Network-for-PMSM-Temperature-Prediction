"""
Verify project setup and environment
Run this first to ensure everything is configured correctly
"""

import sys
import os
from pathlib import Path
import yaml

def check_folder_structure():
    """Check if all required folders exist"""
    print("\n" + "="*60)
    print("CHECKING FOLDER STRUCTURE")
    print("="*60)
    
    required_folders = [
        "data/raw",
        "data/processed",
        "data/analysis/figures",
        "configs",
        "src/data",
        "src/models",
        "src/physics",
        "src/training",
        "src/utils",
        "notebooks",
        "scripts",
        "results/models/checkpoints",
        "results/logs",
        "results/evaluation/figures"
    ]
    
    all_exist = True
    for folder in required_folders:
        path = Path(folder)
        exists = path.exists()
        status = "✅" if exists else "❌"
        print(f"{status} {folder}")
        if not exists:
            all_exist = False
    
    return all_exist

def check_config_files():
    """Check if all config files exist and are valid YAML"""
    print("\n" + "="*60)
    print("CHECKING CONFIG FILES")
    print("="*60)
    
    config_files = [
        "configs/model_config.yaml",
        "configs/training_config.yaml",
        "configs/physics_params.yaml",
        "configs/preprocessing_config.yaml"
    ]
    
    all_valid = True
    for config_file in config_files:
        path = Path(config_file)
        if not path.exists():
            print(f"❌ {config_file} - NOT FOUND")
            all_valid = False
            continue
        
        try:
            with open(path, 'r') as f:
                config = yaml.safe_load(f)
            print(f"✅ {config_file} - Valid YAML ({len(config)} top-level keys)")
        except Exception as e:
            print(f"❌ {config_file} - Invalid YAML: {e}")
            all_valid = False
    
    return all_valid

def check_python_packages():
    """Check if required packages are installed"""
    print("\n" + "="*60)
    print("CHECKING PYTHON PACKAGES")
    print("="*60)
    
    required_packages = [
        "torch",
        "pytorch_lightning",
        "numpy",
        "pandas",
        "sklearn",
        "yaml",
        "tqdm"
    ]
    
    all_installed = True
    for package in required_packages:
        try:
            if package == "sklearn":
                __import__("sklearn")
            elif package == "yaml":
                __import__("yaml")
            else:
                __import__(package)
            
            # Get version
            if package == "torch":
                import torch
                version = torch.__version__
            elif package == "pytorch_lightning":
                import pytorch_lightning
                version = pytorch_lightning.__version__
            elif package == "numpy":
                import numpy
                version = numpy.__version__
            elif package == "pandas":
                import pandas
                version = pandas.__version__
            elif package == "sklearn":
                import sklearn
                version = sklearn.__version__
            else:
                version = "installed"
            
            print(f"✅ {package:20s} - {version}")
        except ImportError:
            print(f"❌ {package:20s} - NOT INSTALLED")
            all_installed = False
    
    return all_installed

def check_src_modules():
    """Check if src package structure is correct"""
    print("\n" + "="*60)
    print("CHECKING SRC PACKAGE STRUCTURE")
    print("="*60)
    
    init_files = [
        "src/__init__.py",
        "src/data/__init__.py",
        "src/models/__init__.py",
        "src/physics/__init__.py",
        "src/training/__init__.py",
        "src/utils/__init__.py"
    ]
    
    all_exist = True
    for init_file in init_files:
        path = Path(init_file)
        exists = path.exists()
        status = "✅" if exists else "❌"
        print(f"{status} {init_file}")
        if not exists:
            all_exist = False
    
    return all_exist

def print_summary(results):
    """Print summary of all checks"""
    print("\n" + "="*60)
    print("SETUP VERIFICATION SUMMARY")
    print("="*60)
    
    checks = [
        ("Folder Structure", results['folders']),
        ("Config Files", results['configs']),
        ("Python Packages", results['packages']),
        ("Src Modules", results['modules'])
    ]
    
    all_passed = all(result for _, result in checks)
    
    for check_name, passed in checks:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{check_name:20s}: {status}")
    
    print("="*60)
    
    if all_passed:
        print("\n🎉 ALL CHECKS PASSED! Ready to proceed.")
        print("\nNext steps:")
        print("  1. Download Paderborn dataset to data/raw/")
        print("  2. Run notebooks/01_dataset_exploration.ipynb")
        return True
    else:
        print("\n⚠️  SOME CHECKS FAILED! Fix issues before proceeding.")
        return False

def main():
    """Run all verification checks"""
    print("\n" + "="*60)
    print("PMSM THERMAL PREDICTION - SETUP VERIFICATION")
    print("="*60)
    print(f"Working directory: {os.getcwd()}")
    print(f"Python version: {sys.version.split()[0]}")
    
    results = {
        'folders': check_folder_structure(),
        'configs': check_config_files(),
        'packages': check_python_packages(),
        'modules': check_src_modules()
    }
    
    success = print_summary(results)
    
    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())
