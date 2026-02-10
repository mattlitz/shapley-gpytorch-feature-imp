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

## Using SHAP Package (Recommended)

This project also includes a SHAP-based implementation that uses the popular [SHAP library](https://github.com/slundberg/shap). SHAP provides optimized implementations and built-in visualization tools.

### Quick Start with SHAP

```python
from shapley_shap import ShapleySHAP
import numpy as np

# Load your trained model and likelihood
# model, likelihood = load_your_model()

# Load your feature data (14 features x 100 images)
X = np.load('features.npy')  # Shape: (14, 100)

# Initialize SHAP calculator
shapley_calc = ShapleySHAP(model, likelihood)

# Compute Shapley values using KernelExplainer (default)
shapley_values, results = shapley_calc.compute_shapley_for_all_images(
    X, explainer_type="kernel"
)

# Or use SamplingExplainer for faster computation
shapley_values, results = shapley_calc.compute_shapley_for_all_images(
    X, explainer_type="sampling", n_samples=1000
)

# Visualize results
shapley_calc.visualize_shapley_values(
    shapley_values, X, save_path="shap_summary.png"
)
```

### Command Line with SHAP

```bash
python compute_feature_importance_shap.py \
    --model path/to/model.pth \
    --data path/to/features.npy \
    --output shapley_results_shap.npz \
    --explainer kernel \
    --visualize \
    --viz-path shap_plot.png
```

### SHAP Explainer Options

- **`kernel`** (KernelExplainer): Model-agnostic, more accurate but slower. Good for understanding exact feature contributions.
- **`sampling`** (SamplingExplainer): Faster approximation, good for quick analysis or when you have many features.

### Advantages of Using SHAP

- **Optimized implementations**: SHAP uses efficient algorithms for Shapley value computation
- **Built-in visualizations**: Generate summary plots, waterfall plots, and more
- **Well-tested**: Widely used and maintained library
- **Flexible baselines**: Easy to use multiple background samples

### Comparison: Custom vs SHAP

| Feature | Custom Implementation | SHAP Package |
|---------|----------------------|--------------|
| Exact computation | ✅ (≤12 features) | ✅ (via KernelExplainer) |
| Monte Carlo | ✅ | ✅ (via SamplingExplainer) |
| Visualization | ❌ | ✅ (built-in) |
| Optimization | Basic | Advanced |
| Maintenance | Custom | Community-maintained |

**Recommendation**: Use SHAP (`shapley_shap.py`) for most use cases, especially if you want visualizations or need faster computation.

## Using sklearn GaussianProcessClassifier with SHAP

This project also includes an implementation for sklearn's `GaussianProcessClassifier` using SHAP. This is useful if you prefer sklearn's API or want to compare results between GPyTorch and sklearn.

### Quick Start with sklearn

```python
from shapley_sklearn import ShapleySklearn
from sklearn.gaussian_process import GaussianProcessClassifier
import numpy as np
import pickle

# Load your trained sklearn model
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

# Load your feature data (14 features x 100 images)
X = np.load('features.npy')  # Shape: (14, 100)

# Initialize SHAP calculator
shapley_calc = ShapleySklearn(model)

# Compute Shapley values using PermutationExplainer (fast for sklearn)
shapley_values, results = shapley_calc.compute_shapley_for_all_images(
    X, explainer_type="permutation"
)

# Or use KernelExplainer for more accurate results
shapley_values, results = shapley_calc.compute_shapley_for_all_images(
    X, explainer_type="kernel"
)

# Visualize results
shapley_calc.visualize_shapley_values(
    shapley_values, X, save_path="shap_summary_sklearn.png"
)
```

### Command Line with sklearn

```bash
python compute_feature_importance_sklearn.py \
    --model path/to/model.pkl \
    --data path/to/features.npy \
    --output shapley_results_sklearn.npz \
    --explainer permutation \
    --visualize \
    --viz-path shap_plot_sklearn.png
```

### sklearn Explainer Options

- **`permutation`** (PermutationExplainer): Fast and efficient, specifically designed for sklearn models. Recommended for sklearn.
- **`kernel`** (KernelExplainer): Model-agnostic, more accurate but slower.
- **`sampling`** (SamplingExplainer): Faster approximation.

### Training a sklearn Model

```python
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
import numpy as np
import pickle

# Load your data
X = np.load('features.npy').T  # Transpose to (100, 14) for sklearn
y = np.load('labels.npy')  # Binary labels, shape: (100,)

# Define kernel (optional)
kernel = RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1)

# Train model
model = GaussianProcessClassifier(kernel=kernel, random_state=42)
model.fit(X, y)

# Save model
with open('sklearn_gpc_model.pkl', 'wb') as f:
    pickle.dump(model, f)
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

## Model Comparison: GPyTorch vs sklearn

| Feature | GPyTorch | sklearn |
|---------|----------|---------|
| **Model Type** | ExactGP with custom kernels | GaussianProcessClassifier |
| **Flexibility** | High (custom kernels, advanced features) | Standard (predefined kernels) |
| **Performance** | Optimized for GPU, scalable | CPU-optimized, good for small-medium datasets |
| **Uncertainty** | Full posterior distribution | Point estimates with uncertainty |
| **SHAP Explainer** | KernelExplainer, SamplingExplainer | PermutationExplainer (recommended), KernelExplainer, SamplingExplainer |
| **Best For** | Research, custom kernels, large datasets | Standard workflows, quick prototyping |

**Note**: Both implementations use SHAP and produce comparable Shapley values. Choose based on your model preference.

## Files

### Custom Implementation (GPyTorch)
- `shapley_gpytorch.py`: Core Shapley value computation module (custom implementation)
- `compute_feature_importance.py`: Command-line interface for custom implementation
- `example_usage.py`: Example usage templates for custom implementation

### SHAP Implementation - GPyTorch (Recommended)
- `shapley_shap.py`: SHAP-based Shapley value computation module for GPyTorch
- `compute_feature_importance_shap.py`: Command-line interface for SHAP with GPyTorch
- `example_usage_shap.py`: Example usage templates for SHAP with GPyTorch

### SHAP Implementation - sklearn
- `shapley_sklearn.py`: SHAP-based Shapley value computation module for sklearn
- `compute_feature_importance_sklearn.py`: Command-line interface for SHAP with sklearn
- `example_usage_sklearn.py`: Example usage templates for sklearn

### Utilities
- `quick_shapley.py`: Quick helper script for GPyTorch

### Utilities
- `quick_shapley.py`: Quick helper script
- `requirements.txt`: Python dependencies (includes SHAP)

## License

This project is provided as-is for research and educational purposes.
