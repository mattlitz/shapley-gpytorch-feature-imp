"""
Main script to compute Shapley values for feature importance in GPyTorch binary classification.

This script loads a trained GPyTorch model and computes Shapley values for each image
to determine which features (mean, variance, and 12 GLCM features) are most important
for the classification decision.
"""

import numpy as np
import torch
import gpytorch
import pickle
import argparse
from pathlib import Path
from shapley_gpytorch import ShapleyGPyTorch


def load_model(model_path: str, model_class, likelihood_class):
    """
    Load a trained GPyTorch model.
    
    Args:
        model_path: Path to saved model state dict
        model_class: The GPyTorch model class
        likelihood_class: The likelihood class
        
    Returns:
        Tuple of (model, likelihood)
    """
    # Load state dict
    state_dict = torch.load(model_path, map_location='cpu')
    
    # Initialize model and likelihood (you'll need to provide the correct dimensions)
    # This is a template - adjust based on your actual model architecture
    model = model_class(state_dict)
    likelihood = likelihood_class()
    
    model.load_state_dict(state_dict['model_state_dict'])
    likelihood.load_state_dict(state_dict['likelihood_state_dict'])
    
    model.eval()
    likelihood.eval()
    
    return model, likelihood


def load_data(data_path: str) -> np.ndarray:
    """
    Load the feature data (14 x 100 numpy array).
    
    Args:
        data_path: Path to numpy file containing features
        
    Returns:
        Array of shape (14, 100) with features for 100 images
    """
    data = np.load(data_path)
    
    if data.shape != (14, 100):
        raise ValueError(f"Expected data shape (14, 100), got {data.shape}")
    
    return data


def main():
    parser = argparse.ArgumentParser(
        description='Compute Shapley values for GPyTorch binary classification model'
    )
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained GPyTorch model (.pth or .pt file)')
    parser.add_argument('--data', type=str, required=True,
                       help='Path to numpy file with features (14 x 100 array)')
    parser.add_argument('--output', type=str, default='shapley_results.npz',
                       help='Output path for Shapley values (default: shapley_results.npz)')
    parser.add_argument('--baseline', type=str, default=None,
                       help='Path to baseline values numpy file (optional)')
    parser.add_argument('--n-samples', type=int, default=None,
                       help='Number of Monte Carlo samples (default: exact for <=12 features)')
    parser.add_argument('--model-class', type=str, default=None,
                       help='Path to Python file with model class definition')
    
    args = parser.parse_args()
    
    # Load data
    print(f"Loading data from {args.data}...")
    X = load_data(args.data)
    print(f"Loaded data shape: {X.shape}")
    
    # Load baseline if provided
    baseline = None
    if args.baseline:
        baseline = np.load(args.baseline)
        print(f"Loaded baseline shape: {baseline.shape}")
    
    # Load model
    print(f"Loading model from {args.model}...")
    # Note: You'll need to provide your actual model loading logic here
    # This is a placeholder - adjust based on your model architecture
    try:
        # Try loading as a complete saved model
        checkpoint = torch.load(args.model, map_location='cpu')
        model = checkpoint['model']
        likelihood = checkpoint['likelihood']
    except:
        # If that fails, you'll need to reconstruct the model
        # This requires knowing your model architecture
        raise ValueError(
            "Could not load model automatically. Please modify this script to "
            "match your model architecture, or save the model with model and likelihood objects."
        )
    
    # Initialize Shapley calculator
    print("Initializing Shapley value calculator...")
    shapley_calc = ShapleyGPyTorch(model, likelihood)
    
    # Compute Shapley values
    print("Computing Shapley values...")
    shapley_values, results_dict = shapley_calc.compute_shapley_for_all_images(
        X, baseline=baseline, n_samples=args.n_samples
    )
    
    # Save results
    print(f"Saving results to {args.output}...")
    np.savez(
        args.output,
        shapley_values=shapley_values,
        feature_names=results_dict['feature_names'],
        mean_importance=results_dict['mean_importance'],
        std_importance=results_dict['std_importance'],
        X=X
    )
    
    # Print summary
    print("\n" + "="*60)
    print("SHAPLEY VALUE SUMMARY")
    print("="*60)
    print(f"\nFeature Importance (mean |Shapley value| across all images):")
    print("-" * 60)
    for i, (name, mean_imp, std_imp) in enumerate(zip(
        results_dict['feature_names'],
        results_dict['mean_importance'],
        results_dict['std_importance']
    )):
        print(f"  {i+1:2d}. {name:15s}: {mean_imp:8.4f} ± {std_imp:8.4f}")
    
    print(f"\nTop 5 most important features overall:")
    top_indices = np.argsort(results_dict['mean_importance'])[::-1][:5]
    for idx in top_indices:
        name = results_dict['feature_names'][idx]
        mean_imp = results_dict['mean_importance'][idx]
        print(f"  - {name}: {mean_imp:.4f}")
    
    print(f"\nResults saved to {args.output}")
    print("="*60)


if __name__ == '__main__':
    main()
