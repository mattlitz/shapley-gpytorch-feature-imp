# Shapley Values for GPyTorch Binary Classification

This project computes Shapley values to determine feature importance for a GPyTorch binary classification model. The model classifies images based on 14 features: mean, variance, and 12 GLCM (Gray-Level Co-occurrence Matrix) features.

## Overview

Shapley values provide a principled way to attribute the model's prediction to each input feature. They satisfy important axioms:
- **Efficiency**: Sum of Shapley values equals the difference between prediction and baseline
- **Symmetry**: Features with equal contributions get equal Shapley values
- **Dummy**: Features that don't affect the output get zero Shapley values
- **Additivity**: Shapley values are additive across models

## Features

- Computes Shapley values for each of 100 images
- Supports exact computation (for ≤12 features) or Monte Carlo approximation
- Provides per-image and aggregate feature importance statistics
- Works with GPyTorch ExactGP models with Bernoulli likelihood

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Quick Start

```python
from shapley_gpytorch import ShapleyGPyTorch
import numpy as np
import torch

# Load your trained model and likelihood
# model, likelihood = load_your_model()

# Load your feature data (14 features x 100 images)
X = np.load('features.npy')  # Shape: (14, 100)

# Initialize Shapley calculator
shapley_calc = ShapleyGPyTorch(model, likelihood)

# Compute Shapley values for all images
shapley_values, results = shapley_calc.compute_shapley_for_all_images(X)

# shapley_values shape: (100, 14) - one row per image, one column per feature
# results contains statistics and top features per image
```

### Command Line Interface

```bash
python compute_feature_importance.py \
    --model path/to/model.pth \
    --data path/to/features.npy \
    --output shapley_results.npz
```

### Options

- `--model`: Path to trained GPyTorch model (.pth or .pt file)
- `--data`: Path to numpy file with features (14 x 100 array)
- `--output`: Output path for Shapley values (default: shapley_results.npz)
- `--baseline`: Optional path to baseline values numpy file
- `--n-samples`: Number of Monte Carlo samples (default: exact for ≤12 features)

### Custom Baseline

You can provide a custom baseline (e.g., mean of training data):

```python
baseline = np.mean(training_features, axis=1)  # Shape: (14,)
shapley_values, results = shapley_calc.compute_shapley_for_all_images(
    X, baseline=baseline
)
```

### Monte Carlo Approximation

For faster computation with many features, use Monte Carlo sampling:

```python
shapley_values, results = shapley_calc.compute_shapley_for_all_images(
    X, n_samples=1000  # Use 1000 Monte Carlo samples
)
```

## Data Format

### Input Features

The input should be a numpy array of shape `(14, 100)`:
- **14 features**: mean, variance, and 12 GLCM features
- **100 images**: one column per image

Feature order (default):
1. `mean`
2. `variance`
3. `glcm_0` through `glcm_11` (12 GLCM features)

### Output

The output includes:
- `shapley_values`: Array of shape `(100, 14)` with Shapley values for each image
- `mean_importance`: Mean absolute Shapley value per feature across all images
- `std_importance`: Standard deviation of Shapley values per feature
- `per_image_importance`: Top 5 features for each image

## Interpreting Shapley Values

- **Positive values**: Feature increases the probability of class 1
- **Negative values**: Feature decreases the probability of class 1
- **Magnitude**: Strength of the feature's effect on the prediction
- **Zero**: Feature has no effect (dummy feature)

## Example: Analyzing Results

```python
import numpy as np

# Load results
results = np.load('shapley_results.npz')
shapley_values = results['shapley_values']
feature_names = results['feature_names']

# Find most important features for image 0
image_idx = 0
feature_importance = shapley_values[image_idx]
top_features = np.argsort(np.abs(feature_importance))[::-1][:5]

print(f"Top 5 features for image {image_idx}:")
for feat_idx in top_features:
    name = feature_names[feat_idx]
    value = feature_importance[feat_idx]
    print(f"  {name}: {value:.4f}")

# Overall feature importance
mean_importance = np.mean(np.abs(shapley_values), axis=0)
print("\nOverall feature importance:")
for name, imp in zip(feature_names, mean_importance):
    print(f"  {name}: {imp:.4f}")
```

## Model Requirements

Your GPyTorch model should:
- Be an `ExactGP` model (subclass of `gpytorch.models.ExactGP`)
- Use `BernoulliLikelihood` for binary classification
- Be in evaluation mode (`model.eval()`)

## Performance Notes

- **Exact computation**: Used automatically for ≤12 features. Time complexity: O(2^n)
- **Monte Carlo approximation**: Used for >12 features or when `n_samples` is specified. Time complexity: O(n_samples × n_features)
- For 14 features and 100 images, exact computation may take several minutes. Consider using Monte Carlo with `n_samples=1000` for faster results.

## Files

- `shapley_gpytorch.py`: Core Shapley value computation module
- `compute_feature_importance.py`: Command-line interface
- `example_usage.py`: Example usage templates
- `requirements.txt`: Python dependencies

## License

This project is provided as-is for research and educational purposes.
