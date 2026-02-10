"""
Shapley value computation for GPyTorch binary classification models.
Computes feature importance using Shapley values for each image in the dataset.
"""

import numpy as np
import torch
import gpytorch
from itertools import combinations
from typing import List, Tuple, Optional
import warnings


class ShapleyGPyTorch:
    """
    Computes Shapley values for GPyTorch binary classification models.

    Shapley values provide a fair way to attribute the model's prediction
    to each input feature, satisfying efficiency, symmetry, dummy, and additivity axioms.
    """

    def __init__(
        self,
        model: gpytorch.models.ExactGP,
        likelihood: gpytorch.likelihoods.BernoulliLikelihood,
    ):
        """
        Initialize Shapley value calculator.

        Args:
            model: Trained GPyTorch ExactGP model
            likelihood: Trained BernoulliLikelihood for binary classification
        """
        self.model = model
        self.likelihood = likelihood
        self.model.eval()
        self.likelihood.eval()

    def _predict_proba(self, X: torch.Tensor) -> np.ndarray:
        """
        Get probability predictions from the GPyTorch model.

        Args:
            X: Input tensor of shape (n_samples, n_features)

        Returns:
            Array of probabilities for class 1
        """
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            observed_pred = self.likelihood(self.model(X))
            probs = observed_pred.mean
            # Convert to numpy and ensure probabilities are in [0, 1]
            probs = torch.sigmoid(probs).numpy()
        return probs

    def _compute_marginal_contribution(
        self, X: torch.Tensor, feature_idx: int, subset: set, baseline: torch.Tensor
    ) -> float:
        """
        Compute marginal contribution of a feature to a subset.

        Shapley value formula: φ_i = Σ_{S ⊆ N\{i}} [|S|!(n-|S|-1)!/n!] * [f(S ∪ {i}) - f(S)]

        Args:
            X: Input sample (1, n_features)
            feature_idx: Index of the feature to evaluate
            subset: Set of feature indices already in the coalition (S)
            baseline: Baseline values (typically mean or zeros)

        Returns:
            Marginal contribution value: f(S ∪ {i}) - f(S)
        """
        n_features = X.shape[1]

        # Create input with only subset features (S): f(S)
        X_subset = baseline.clone()
        for idx in subset:
            X_subset[0, idx] = X[0, idx]

        # Create input with subset + feature (S ∪ {i}): f(S ∪ {i})
        X_subset_with_feature = X_subset.clone()
        X_subset_with_feature[0, feature_idx] = X[0, feature_idx]

        # Get predictions
        pred_subset = self._predict_proba(X_subset)[0]
        pred_subset_with_feature = self._predict_proba(X_subset_with_feature)[0]

        # Marginal contribution: f(S ∪ {i}) - f(S)
        return pred_subset_with_feature - pred_subset

    def compute_shapley_values(
        self,
        X: torch.Tensor,
        baseline: Optional[torch.Tensor] = None,
        n_samples: Optional[int] = None,
    ) -> np.ndarray:
        """
        Compute Shapley values for a single sample.

        Args:
            X: Input sample of shape (1, n_features)
            baseline: Baseline values for missing features. If None, uses mean of training data.
                     Shape should be (1, n_features)
            n_samples: Number of samples for Monte Carlo approximation. If None, uses exact computation.
                      For n_features > 10, exact computation becomes expensive.

        Returns:
            Shapley values array of shape (n_features,)
        """
        n_features = X.shape[1]

        if baseline is None:
            # Use zeros as baseline (common for normalized features)
            baseline = torch.zeros_like(X)

        if n_samples is None:
            # Use exact computation for small feature sets
            if n_features <= 12:
                return self._compute_exact_shapley(X, baseline)
            else:
                # Use Monte Carlo approximation for larger feature sets
                n_samples = 1000
                warnings.warn(
                    f"Using Monte Carlo approximation with {n_samples} samples for {n_features} features"
                )

        return self._compute_monte_carlo_shapley(X, baseline, n_samples)

    def _compute_exact_shapley(
        self, X: torch.Tensor, baseline: torch.Tensor
    ) -> np.ndarray:
        """
        Compute exact Shapley values using all possible coalitions.

        Args:
            X: Input sample (1, n_features)
            baseline: Baseline values (1, n_features)

        Returns:
            Shapley values array
        """
        n_features = X.shape[1]
        shapley_values = np.zeros(n_features)

        # Iterate over all features
        for feature_idx in range(n_features):
            # Iterate over all possible subsets (coalitions) without this feature
            for subset_size in range(n_features):
                for subset in combinations(range(n_features), subset_size):
                    if feature_idx in subset:
                        continue

                    subset_set = set(subset)
                    # Weight: |S|!(n - |S| - 1)! / n!
                    weight = (
                        np.math.factorial(len(subset_set))
                        * np.math.factorial(n_features - len(subset_set) - 1)
                        / np.math.factorial(n_features)
                    )

                    # Marginal contribution
                    marginal = self._compute_marginal_contribution(
                        X, feature_idx, subset_set, baseline
                    )
                    shapley_values[feature_idx] += weight * marginal

        return shapley_values

    def _compute_monte_carlo_shapley(
        self, X: torch.Tensor, baseline: torch.Tensor, n_samples: int
    ) -> np.ndarray:
        """
        Compute Shapley values using Monte Carlo sampling approximation.

        Args:
            X: Input sample (1, n_features)
            baseline: Baseline values (1, n_features)
            n_samples: Number of Monte Carlo samples

        Returns:
            Shapley values array
        """
        n_features = X.shape[1]
        shapley_values = np.zeros(n_features)

        for _ in range(n_samples):
            # Random permutation of features
            permutation = np.random.permutation(n_features)

            # Compute marginal contributions in this permutation order
            for i, feature_idx in enumerate(permutation):
                # Features that come before this one in the permutation
                subset = set(permutation[:i])

                # Marginal contribution
                marginal = self._compute_marginal_contribution(
                    X, feature_idx, subset, baseline
                )
                shapley_values[feature_idx] += marginal

        # Average over all samples
        shapley_values /= n_samples

        return shapley_values

    def compute_shapley_for_all_images(
        self,
        X: np.ndarray,
        baseline: Optional[np.ndarray] = None,
        n_samples: Optional[int] = None,
        feature_names: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, dict]:
        """
        Compute Shapley values for all images in the dataset.

        Args:
            X: Input array of shape (n_features, n_images) = (14, 100)
            baseline: Baseline values for missing features. If None, uses zeros.
                     Shape should be (n_features,)
            n_samples: Number of samples for Monte Carlo approximation. If None, uses exact computation.
            feature_names: Optional list of feature names for better interpretability.
                          Default: ['mean', 'variance', 'glcm_0', ..., 'glcm_11']

        Returns:
            Tuple of:
            - shapley_values: Array of shape (n_images, n_features) with Shapley values
            - results_dict: Dictionary with per-image and per-feature statistics
        """
        n_features, n_images = X.shape

        if feature_names is None:
            feature_names = ["mean", "variance"] + [f"glcm_{i}" for i in range(12)]

        if baseline is None:
            baseline = np.zeros(n_features)

        # Convert to torch tensors
        X_torch = torch.FloatTensor(X.T)  # (n_images, n_features)
        baseline_torch = torch.FloatTensor(baseline).unsqueeze(0)  # (1, n_features)

        shapley_values = np.zeros((n_images, n_features))

        print(f"Computing Shapley values for {n_images} images...")
        for img_idx in range(n_images):
            if (img_idx + 1) % 10 == 0:
                print(f"  Processed {img_idx + 1}/{n_images} images...")

            X_sample = X_torch[img_idx : img_idx + 1]  # (1, n_features)
            shapley_values[img_idx] = self.compute_shapley_values(
                X_sample, baseline_torch, n_samples
            )

        print(f"Completed computing Shapley values for all {n_images} images.")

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
                    )[
                        :5
                    ],  # Top 5 features
                }
                for i in range(n_images)
            ],
        }

        return shapley_values, results_dict
