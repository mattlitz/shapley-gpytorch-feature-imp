"""
Main script to compute Shapley values using SHAP package for sklearn GaussianProcessClassifier.

This script loads a trained sklearn GaussianProcessClassifier model and uses SHAP to compute
Shapley values for each image to determine which features are most important for classification.
"""

import numpy as np
import pickle
import argparse
from pathlib import Path
from sklearn.gaussian_process import GaussianProcessClassifier
from shapley_sklearn import ShapleySklearn


def load_model(model_path: str) -> GaussianProcessClassifier:
    """
    Load a trained sklearn GaussianProcessClassifier model.

    Args:
        model_path: Path to saved model (pickle file or joblib file)

    Returns:
        Trained GaussianProcessClassifier
    """
    # Try loading as pickle
    try:
        with open(model_path, "rb") as f:
            model = pickle.load(f)
    except:
        # Try loading as joblib
        try:
            import joblib
            model = joblib.load(model_path)
        except:
            raise ValueError(
                f"Could not load model from {model_path}. "
                "Please ensure it's saved as pickle (.pkl) or joblib (.joblib) file."
            )
    
    if not isinstance(model, GaussianProcessClassifier):
        raise ValueError(
            f"Loaded model is not a GaussianProcessClassifier. Got {type(model)}"
        )
    
    return model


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
        description="Compute Shapley values using SHAP for sklearn GaussianProcessClassifier"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to trained sklearn GaussianProcessClassifier (.pkl or .joblib file)",
    )
    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to numpy file with features (14 x 100 array)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="shapley_results_sklearn.npz",
        help="Output path for Shapley values (default: shapley_results_sklearn.npz)",
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default=None,
        help="Path to baseline values numpy file (optional)",
    )
    parser.add_argument(
        "--explainer",
        type=str,
        default="kernel",
        choices=["kernel", "sampling", "permutation"],
        help="Type of SHAP explainer to use (default: kernel)",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=None,
        help="Number of samples for explainer (default: auto)",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Generate SHAP visualization plots",
    )
    parser.add_argument(
        "--viz-path",
        type=str,
        default="shap_plot_sklearn.png",
        help="Path to save visualization (default: shap_plot_sklearn.png)",
    )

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
    print(f"Loading sklearn model from {args.model}...")
    model = load_model(args.model)
    print(f"Model loaded: {type(model).__name__}")

    # Initialize SHAP calculator
    print("Initializing SHAP-based Shapley value calculator...")
    shapley_calc = ShapleySklearn(model)

    # Compute Shapley values
    print("Computing Shapley values using SHAP...")
    shapley_values, results_dict = shapley_calc.compute_shapley_for_all_images(
        X,
        baseline=baseline,
        explainer_type=args.explainer,
        n_samples=args.n_samples,
    )

    # Save results
    print(f"Saving results to {args.output}...")
    np.savez(
        args.output,
        shapley_values=shapley_values,
        feature_names=results_dict["feature_names"],
        mean_importance=results_dict["mean_importance"],
        std_importance=results_dict["std_importance"],
        X=X,
    )

    # Print summary
    print("\n" + "=" * 60)
    print("SHAPLEY VALUE SUMMARY (using SHAP with sklearn)")
    print("=" * 60)
    print(f"\nFeature Importance (mean |Shapley value| across all images):")
    print("-" * 60)
    for i, (name, mean_imp, std_imp) in enumerate(
        zip(
            results_dict["feature_names"],
            results_dict["mean_importance"],
            results_dict["std_importance"],
        )
    ):
        print(f"  {i+1:2d}. {name:15s}: {mean_imp:8.4f} ± {std_imp:8.4f}")

    print(f"\nTop 5 most important features overall:")
    top_indices = np.argsort(results_dict["mean_importance"])[::-1][:5]
    for idx in top_indices:
        name = results_dict["feature_names"][idx]
        mean_imp = results_dict["mean_importance"][idx]
        print(f"  - {name}: {mean_imp:.4f}")

    # Generate visualization if requested
    if args.visualize:
        print(f"\nGenerating SHAP visualization...")
        shapley_calc.visualize_shapley_values(
            shapley_values, X, save_path=args.viz_path
        )
        print(f"Visualization saved to {args.viz_path}")

    print(f"\nResults saved to {args.output}")
    print("=" * 60)


if __name__ == "__main__":
    main()
