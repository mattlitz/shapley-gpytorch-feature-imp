"""
Example usage script for computing Shapley values with sklearn GaussianProcessClassifier and SHAP.

This script demonstrates how to use the ShapleySklearn class to compute
feature importance for your binary classification model using sklearn and SHAP.
"""

import numpy as np
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
import pickle
from shapley_sklearn import ShapleySklearn


def example_train_and_use():
    """
    Example of training a sklearn GaussianProcessClassifier and computing Shapley values.
    """
    # ============================================================
    # STEP 1: Load your feature data
    # ============================================================
    # Load your 14 x 100 numpy array
    # X should have shape (14, 100) where:
    #   - 14 features: mean, variance, and 12 GLCM features
    #   - 100 images
    # X = np.load("path/to/your/features.npy")  # Shape: (14, 100)
    # y = np.load("path/to/your/labels.npy")  # Shape: (100,) - binary labels

    # Verify shape
    # assert X.shape == (14, 100), f"Expected shape (14, 100), got {X.shape}"

    # ============================================================
    # STEP 2: Train sklearn GaussianProcessClassifier (optional)
    # ============================================================
    # If you already have a trained model, skip to STEP 3

    # Transpose X to (n_samples, n_features) for sklearn
    # X_train = X.T  # (100, 14)

    # Define kernel (optional - sklearn has defaults)
    # kernel = RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1)

    # Train model
    # model = GaussianProcessClassifier(kernel=kernel, random_state=42)
    # model.fit(X_train, y)

    # Save model
    # with open("sklearn_gpc_model.pkl", "wb") as f:
    #     pickle.dump(model, f)
    # print("Model saved to sklearn_gpc_model.pkl")

    print("NOTE: This is a template. Replace with your actual model loading/training code.")


def example_use_existing_model():
    """
    Example of using an existing trained sklearn GaussianProcessClassifier.
    """
    # ============================================================
    # STEP 1: Load your trained model
    # ============================================================
    # Option 1: Load from pickle
    # with open("path/to/your/model.pkl", "rb") as f:
    #     model = pickle.load(f)

    # Option 2: Load from joblib
    # import joblib
    # model = joblib.load("path/to/your/model.joblib")

    # Verify it's a GaussianProcessClassifier
    # assert isinstance(model, GaussianProcessClassifier), "Model must be GaussianProcessClassifier"

    # ============================================================
    # STEP 2: Load your feature data
    # ============================================================
    # Load your 14 x 100 numpy array
    # X = np.load("path/to/your/features.npy")  # Shape: (14, 100)

    # ============================================================
    # STEP 3: Initialize SHAP calculator
    # ============================================================
    # shapley_calc = ShapleySklearn(model)

    # ============================================================
    # STEP 4: Compute Shapley values for all images
    # ============================================================
    # Option 1: Use default baseline (mean of data) with KernelExplainer
    # shapley_values, results = shapley_calc.compute_shapley_for_all_images(
    #     X, explainer_type="kernel"
    # )

    # Option 2: Use PermutationExplainer (fast, good for sklearn)
    # shapley_values, results = shapley_calc.compute_shapley_for_all_images(
    #     X, explainer_type="permutation"
    # )

    # Option 3: Use SamplingExplainer for faster computation
    # shapley_values, results = shapley_calc.compute_shapley_for_all_images(
    #     X, explainer_type="sampling", n_samples=1000
    # )

    # Option 4: Use custom baseline
    # baseline = np.mean(X, axis=1)  # Mean across images, shape: (14,)
    # shapley_values, results = shapley_calc.compute_shapley_for_all_images(
    #     X, baseline=baseline, explainer_type="kernel"
    # )

    # ============================================================
    # STEP 5: Analyze results
    # ============================================================
    # shapley_values shape: (100, 14) - one row per image, one column per feature

    # Get most important features for a specific image
    # image_idx = 0
    # feature_importance = shapley_values[image_idx]
    # top_features = np.argsort(np.abs(feature_importance))[::-1][:5]
    # print(f"Top 5 features for image {image_idx}:")
    # for feat_idx in top_features:
    #     print(f"  Feature {feat_idx}: Shapley value = {feature_importance[feat_idx]:.4f}")

    # Get overall feature importance across all images
    # mean_importance = np.mean(np.abs(shapley_values), axis=0)
    # print("\nOverall feature importance (mean |Shapley value|):")
    # for i, imp in enumerate(mean_importance):
    #     print(f"  Feature {i}: {imp:.4f}")

    # ============================================================
    # STEP 6: Visualize results using SHAP plots
    # ============================================================
    # shapley_calc.visualize_shapley_values(
    #     shapley_values, X, save_path="shap_summary_sklearn.png"
    # )

    # ============================================================
    # STEP 7: Save results
    # ============================================================
    # np.savez(
    #     "shapley_results_sklearn.npz",
    #     shapley_values=shapley_values,
    #     feature_names=results["feature_names"],
    #     mean_importance=results["mean_importance"],
    # )

    print(
        "Example usage template created. Modify this script with your actual model and data."
    )


def example_complete_workflow():
    """
    Complete workflow: train model, compute Shapley values, and visualize.
    """
    # # Load data
    # X = np.load("features.npy")  # (14, 100)
    # y = np.load("labels.npy")  # (100,)
    #
    # # Prepare data for sklearn (transpose to n_samples x n_features)
    # X_train = X.T  # (100, 14)
    #
    # # Train model
    # from sklearn.gaussian_process.kernels import RBF, WhiteKernel
    # kernel = RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1)
    # model = GaussianProcessClassifier(kernel=kernel, random_state=42)
    # model.fit(X_train, y)
    #
    # # Compute Shapley values
    # shapley_calc = ShapleySklearn(model)
    # shapley_values, results = shapley_calc.compute_shapley_for_all_images(
    #     X, explainer_type="permutation"  # Fast for sklearn
    # )
    #
    # # Visualize
    # shapley_calc.visualize_shapley_values(
    #     shapley_values, X, save_path="shap_summary.png"
    # )
    #
    # # Save results
    # np.savez("results.npz", shapley_values=shapley_values, **results)

    print("Complete workflow template. Uncomment and modify as needed.")


if __name__ == "__main__":
    example_use_existing_model()
