"""
Shapley value computation using SHAP package for sklearn GaussianProcessClassifier.

This module uses the SHAP (SHapley Additive exPlanations) package to compute
feature importance for sklearn's GaussianProcessClassifier models.
"""

import numpy as np
from sklearn.gaussian_process import GaussianProcessClassifier
import shap
from typing import List, Tuple, Optional
import warnings


class ShapleySklearn:
    """
    Computes Shapley values for sklearn GaussianProcessClassifier using SHAP.
    
    This class wraps a sklearn GaussianProcessClassifier to work with SHAP's explainers.
    """

    def __init__(self, model: GaussianProcessClassifier):
        """
        Initialize SHAP-based Shapley value calculator for sklearn model.

        Args:
            model: Trained sklearn GaussianProcessClassifier
        """
        self.model = model

    def _predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict probability for class 1 using the sklearn model.
        
        This is a wrapper function that SHAP can use.
        
        Args:
            X: Input array of shape (n_samples, n_features)
            
        Returns:
            Array of probabilities for class 1, shape (n_samples,)
        """
        # Get probabilities for both classes
        probs = self.model.predict_proba(X)
        # Return probability of positive class (class 1)
        # For binary classification, this is typically the second column
        if probs.shape[1] == 2:
            return probs[:, 1]
        else:
            # If only one class probability is returned, use it
            return probs[:, 0] if probs.shape[1] == 1 else probs

    def compute_shapley_for_all_images(
        self,
        X: np.ndarray,
        baseline: Optional[np.ndarray] = None,
        explainer_type: str = "kernel",
        n_samples: Optional[int] = None,
        feature_names: Optional[List[str]] = None,
        **shap_kwargs,
    ) -> Tuple[np.ndarray, dict]:
        """
        Compute Shapley values for all images using SHAP.

        Args:
            X: Input array of shape (n_features, n_images) = (14, 100)
            baseline: Baseline values for missing features. If None, uses mean of X.
                     Shape should be (n_features,) or (n_baseline_samples, n_features)
            explainer_type: Type of SHAP explainer to use. Options:
                          - "kernel": KernelExplainer (model-agnostic, slower but accurate)
                          - "sampling": SamplingExplainer (faster approximation)
                          - "permutation": PermutationExplainer (fast, good for sklearn)
            n_samples: Number of samples for explainer. For KernelExplainer, this is
                      the number of background samples. For SamplingExplainer, this is
                      the number of evaluation samples.
            feature_names: Optional list of feature names for better interpretability.
                          Default: ['mean', 'variance', 'glcm_0', ..., 'glcm_11']
            **shap_kwargs: Additional keyword arguments passed to SHAP explainer

        Returns:
            Tuple of:
            - shapley_values: Array of shape (n_images, n_features) with Shapley values
            - results_dict: Dictionary with per-image and per-feature statistics
        """
        n_features, n_images = X.shape

        if feature_names is None:
            feature_names = ["mean", "variance"] + [f"glcm_{i}" for i in range(12)]

        # Transpose X to (n_images, n_features) for SHAP
        X_shap = X.T  # (100, 14)

        # Set up baseline
        if baseline is None:
            # Use mean of the data as baseline
            baseline = np.mean(X_shap, axis=0, keepdims=True)  # (1, 14)
            print(f"Using mean of data as baseline: {baseline.shape}")
        else:
            baseline = np.atleast_2d(baseline)  # Ensure 2D
            if baseline.shape[0] == 1:
                print(f"Using provided baseline: {baseline.shape}")
            else:
                print(f"Using {baseline.shape[0]} background samples as baseline")

        # Initialize explainer
        print(f"Initializing SHAP {explainer_type} explainer...")
        
        if explainer_type == "kernel":
            # KernelExplainer: model-agnostic, uses sampling
            explainer = shap.KernelExplainer(
                self._predict_proba,
                baseline,
                **shap_kwargs
            )
        elif explainer_type == "sampling":
            # SamplingExplainer: faster for many features
            explainer = shap.SamplingExplainer(
                self._predict_proba,
                baseline,
                **shap_kwargs
            )
        elif explainer_type == "permutation":
            # PermutationExplainer: fast, good for sklearn models
            # Note: PermutationExplainer doesn't use baseline, it uses the full dataset
            explainer = shap.PermutationExplainer(
                self._predict_proba,
                X_shap[:min(50, len(X_shap))],  # Use subset for background
                **shap_kwargs
            )
        else:
            raise ValueError(
                f"Unknown explainer_type: {explainer_type}. "
                "Choose 'kernel', 'sampling', or 'permutation'."
            )

        # Compute Shapley values for all images
        print(f"Computing Shapley values for {n_images} images...")
        
        if n_samples is None:
            # Default: use more samples for better accuracy
            if explainer_type == "permutation":
                n_samples = None  # PermutationExplainer has different API
            else:
                n_samples = 1000 if explainer_type == "sampling" else "auto"
        
        # Compute Shapley values
        if explainer_type == "permutation":
            shap_values = explainer.shap_values(X_shap, **shap_kwargs)
        else:
            shap_values = explainer.shap_values(
                X_shap,
                nsamples=n_samples,
                **{k: v for k, v in shap_kwargs.items() if k not in ["nsamples"]}
            )

        # Handle binary classification output
        # SHAP may return a list for binary classification (one per class)
        if isinstance(shap_values, list):
            # For binary classification, use the positive class (index 1)
            shapley_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        else:
            shapley_values = shap_values

        print(f"Completed computing Shapley values. Shape: {shapley_values.shape}")

        # Compute statistics
        results_dict = {
            "shapley_values": shapley_values,
            "feature_names": feature_names,
            "mean_importance": np.mean(np.abs(shapley_values), axis=0),
            "std_importance": np.std(shapley_values, axis=0),
            "per_image_importance": [
                {
                    "image_idx": i,
                    "top_features": sorted(
                        zip(feature_names, shapley_values[i]),
                        key=lambda x: abs(x[1]),
                        reverse=True,
                    )[:5],  # Top 5 features
                }
                for i in range(n_images)
            ],
            "explainer_type": explainer_type,
        }

        return shapley_values, results_dict

    def visualize_shapley_values(
        self,
        shapley_values: np.ndarray,
        X: np.ndarray,
        feature_names: Optional[List[str]] = None,
        image_indices: Optional[List[int]] = None,
        save_path: Optional[str] = None,
    ):
        """
        Visualize Shapley values using SHAP's visualization tools.

        Args:
            shapley_values: Shapley values array of shape (n_images, n_features)
            X: Original feature array of shape (n_features, n_images)
            feature_names: Optional list of feature names
            image_indices: Optional list of image indices to visualize. If None, shows summary.
            save_path: Optional path to save the plot
        """
        if feature_names is None:
            feature_names = ["mean", "variance"] + [f"glcm_{i}" for i in range(12)]

        # Transpose X to (n_images, n_features)
        X_shap = X.T

        # Create SHAP Explanation object for visualization
        shap_explanation = shap.Explanation(
            values=shapley_values,
            base_values=np.zeros(len(shapley_values)),  # Baseline predictions
            data=X_shap,
            feature_names=feature_names,
        )

        if image_indices is not None:
            # Visualize specific images
            shap.plots.waterfall(shap_explanation[image_indices[0]], show=False)
            if save_path:
                import matplotlib.pyplot as plt
                plt.savefig(save_path)
                plt.close()
        else:
            # Summary plot
            shap.plots.bar(shap_explanation, show=False)
            if save_path:
                import matplotlib.pyplot as plt
                plt.savefig(save_path)
                plt.close()
