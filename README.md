# Integrating ROI-Level Structural Biomarkers with Feature-Enhanced Neural Models for PD Cognitive Classification

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![License](https://img.shields.io/badge/License-CC%20BY--NC--ND%204.0-lightgrey.svg)

---

## ⚠️ License & Usage Policy

**This work is licensed under the Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0) License.**

> **⚠️ Usage Policy**: This software is for **academic research purposes only**. Unauthorized commercial use, modification, distribution of modified versions, or incorporation into commercial products is strictly prohibited without prior written consent from the authors.

**What this means:**
- ✅ **You may**: Share and use this code for academic research and educational purposes
- ❌ **You may NOT**: Use this code commercially, modify it, or distribute modified versions
- 📝 **You must**: Provide appropriate attribution to the original authors

For full license details, see [LICENSE](LICENSE) file or visit [Creative Commons](https://creativecommons.org/licenses/by-nc-nd/4.0/).

---

## Abstract

This repository implements a deep learning framework for classifying Parkinson's Disease (PD) cognitive stages using white-matter structural connectivity (SC) matrices derived from diffusion tensor imaging. The methodology integrates biologically informed structural priors through a two-stage pipeline: (1) statistical feature selection using Lasso regression and Mantel test to identify 25 key regions of interest (ROIs) as structural biomarkers, and (2) a feature-enhanced fully convolutional network (FCN) that incorporates these ROIs via a dual-attention mechanism (spatial and channel attention). The model achieves superior performance (AUC: 0.86-0.92) compared to baseline FCN architectures across three binary classification tasks: Healthy Controls (HC) vs. PD-Early Mild Cognitive Impairment (PD-EMCI), HC vs. PD-Late Mild Cognitive Impairment (PD-LMCI), and PD-EMCI vs. PD-LMCI. The implementation provides a complete Streamlit-based interface for data processing, statistical analysis, model training, and result visualization.

---

## Framework Architecture

The analytical pipeline consists of four core modules that mirror the methodology described in the manuscript:

```
data_loader.py → analysis_utils.py → model.py → train_utils.py → app.py
```

### 1. **Data Loading** (`data_loader.py`)
- **Function**: Ingests pre-processed 90×90 FA-weighted SC matrices from `.mat` files and clinical metadata from CSV
- **Key Features**:
  - Automatic matrix extraction from MATLAB files (handles multiple key formats)
  - Subject ID matching between SC matrices and clinical data
  - Task-specific filtering for three binary classification scenarios

### 2. **Statistical Feature Selection** (`analysis_utils.py`)
- **Function**: Identifies biologically relevant ROIs using statistical methods
- **Pipeline**:
  1. **Node Strength Computation**: Calculates row sums (connectivity strength) for each ROI
  2. **Lasso Regression**: Predicts clinical scores (MoCA, GDS, CDR, FAQ) from node strength features
     - Selects ROIs where Pearson R > 0.7 and coefficient ≠ 0
  3. **Mantel Test Validation**: Validates structure-behavior correlation using 1000 permutations
     - Computes distance matrices: SC similarity (1 - correlation) vs. clinical score distance
- **Output**: Binary ROI mask (90×1) identifying 25 key structural biomarkers

### 3. **Deep Learning Model** (`model.py`)
- **Architecture**: Fully Convolutional Encoder-Decoder Network (`FCNClassifier`)
  
  **Encoder Pathway**:
  - Input: `(B, 1, 90, 90)` SC matrices
  - Block 1: `Conv2d(1→32, kernel=(1,4), stride=(1,2))` → `(B, 32, 90, 45)`
  - Block 2: `Conv2d(32→64, kernel=(1,3), stride=(1,3))` → `(B, 64, 90, 15)`
  - Block 3 (Bottleneck): `Conv2d(64→128, kernel=(1,3), stride=(1,3))` → `(B, 128, 90, 5)`

  **Feature Enhancement Module** (optional, activated when `use_enhancement=True`):
  - **ROI Projection**: Applies binary mask to bottleneck features
  - **Spatial Attention**: Channel-wise pooling → Conv2d → Sigmoid
  - **Channel Attention**: Global average pooling → MLP → Sigmoid
  - **Fusion Rule**: `Enhanced = Features ⊙ ROI_Mask ⊙ Spatial_Attn ⊙ Channel_Attn` (element-wise multiplication)
  
  **Decoder Pathway**:
  - Symmetric transposed convolutions: `(B, 128, 90, 5)` → `(B, 64, 90, 15)` → `(B, 32, 90, 45)` → `(B, 1, 90, 90)`
  
  **Classification Head**:
  - Flatten → MLP(8100→512→2) → Binary logits

### 4. **Training & Evaluation** (`train_utils.py`)
- **Hyperparameter Tuning**: 10-fold cross-validation
  - Grid search: Learning Rate ∈ {1e-3, 1e-4}, Batch Size ∈ {16, 32}
  - 50 epochs per fold
- **Final Evaluation**: 100 random hold-out iterations (80/20 train/test split)
- **Metrics**: Accuracy (ACC), Area Under ROC Curve (AUC), Sensitivity (SEN), Specificity (SPE)

### 5. **User Interface** (`app.py`)
- **Framework**: Streamlit web application
- **Features**:
  - Interactive data upload and task selection
  - Real-time statistical analysis visualization (T-test heatmaps, ROI selection)
  - Training progress tracking
  - Publication-quality visualizations (ROC curves with confidence intervals, correlation matrices)

---

## Installation & Usage

### Prerequisites

- Python 3.11 or higher
- CUDA-capable GPU (recommended for training)

### Installation

1. **Clone the repository**:
```bash
git clone https://github.com/yourusername/PD-MCI.git
cd PD-MCI
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

### Usage

1. **Launch the Streamlit application**:
```bash
streamlit run app.py
```

2. **Using the Web Interface**:
   - Upload `.mat` files containing 90×90 SC matrices
   - Upload CSV file with clinical data (columns: `Subject_ID`, `Group`, `MoCA`, `GDS`, `CDR`, `FAQ`)
   - Select classification task from dropdown menu
   - Toggle "Enable Feature Enhancement" to use the enhanced model
   - Click "Load Data" to process inputs
   - Run "Statistical Analysis" to generate ROI mask
   - Start "Training" to perform 10-fold CV + 100 hold-out evaluations
   - View results and visualizations in the main panel

3. **Programmatic Usage** (Python API):
```python
from data_loader import load_clinical_data, match_data, filter_task
from analysis_utils import run_feature_selection_pipeline
from model import FCNClassifier
from train_utils import cross_validation_hyperparameter_search, random_holdout_evaluation

# Load and process data
clinical_df = load_clinical_data('clinical_data.csv')
data_dict = match_data('mat_files/', clinical_df)
matrices, labels, clinical_df_filtered = filter_task(data_dict, "HC vs PD-EMCI")

# Feature selection
roi_mask, results = run_feature_selection_pipeline(matrices, clinical_df_filtered)

# Train model
best_hparams = cross_validation_hyperparameter_search(
    matrices, labels, roi_mask, use_enhancement=True
)
final_results = random_holdout_evaluation(
    matrices, labels, roi_mask, use_enhancement=True, 
    best_hparams=best_hparams, n_runs=100
)
```

---

## Dataset Structure

### Input Format

1. **Structural Connectivity Matrices** (`.mat` files):
   - Format: MATLAB `.mat` files containing 90×90 connectivity matrices
   - Naming convention: Subject ID should be extractable from filename (e.g., `3001.mat` or `sub-3001.mat`)
   - Matrix keys: Automatically detects matrices under keys `'connectivity'`, `'data'`, or first 90×90 array found
   - Data source: PPMI (Parkinson's Progression Markers Initiative) or compatible datasets

2. **Clinical Data** (CSV file):
   - Required columns:
     | Column | Type | Description |
     |--------|------|-------------|
     | `Subject_ID` | string | Unique subject identifier (must match `.mat` filename) |
     | `Group` | string | One of: `"HC"`, `"PD-EMCI"`, `"PD-LMCI"` |
     | `MoCA` | float | Montreal Cognitive Assessment score |
     | `GDS` | float | Geriatric Depression Scale score |
     | `CDR` | float | Clinical Dementia Rating |
     | `FAQ` | float | Functional Activities Questionnaire score |
   
   - Example:
   ```csv
   Subject_ID,Group,MoCA,GDS,CDR,FAQ
   3001,HC,28.0,2.0,0.0,0.0
   3002,PD-EMCI,24.0,5.0,0.5,2.0
   3003,PD-LMCI,20.0,8.0,1.0,8.0
   ```

### Data Preprocessing

- Missing values in required columns are automatically dropped
- Invalid group labels raise errors
- Matrices are validated to ensure 90×90 dimensions

---

## Repository Structure

```
PD-MCI/
│
├── data_loader.py          # Data ingestion and filtering utilities
├── analysis_utils.py       # Statistical analysis (T-test, Lasso, Mantel test)
├── model.py                # FCNClassifier with Feature Enhancement Module
├── train_utils.py          # Training loops and evaluation protocols
├── app.py                  # Streamlit user interface
├── requirements.txt        # Python dependencies
├── README.md              # This file
└── LICENSE                # CC BY-NC-ND 4.0 license file
```

### Module Dependencies

- `data_loader.py`: Standalone (uses `scipy`, `pandas`, `numpy`)
- `analysis_utils.py`: Depends on `data_loader.py` (uses `scikit-learn`, `scikit-bio`)
- `model.py`: Standalone (uses `torch`, `numpy`)
- `train_utils.py`: Depends on `model.py`, `analysis_utils.py` (uses `torch`, `scikit-learn`)
- `app.py`: Depends on all modules (uses `streamlit`, `plotly`)

---

## Results

The Feature-Enhanced FCN model demonstrates superior performance compared to baseline architectures:

### Performance Metrics

- **AUC**: 0.86-0.92 (across three classification tasks)
- **Accuracy**: Significantly improved over baseline FCN
- **Sensitivity & Specificity**: Balanced performance for clinical applicability

### Visualization Capabilities

The Streamlit interface provides:

1. **ROC Curves**: Average ROC across 100 runs with shaded confidence intervals (mean ± standard deviation)
2. **T-Test Heatmaps**: Statistical significance maps (90×90) for group comparisons
3. **ROI Selection Visualization**: Bar charts showing selected structural biomarkers
4. **Correlation Analysis**: Predicted vs. actual clinical score correlations (MoCA, GDS, CDR, FAQ)

### Key Findings

- The integration of 25 ROI-level structural priors via the Feature Enhancement Module significantly improves classification performance
- The dual-attention mechanism (spatial + channel) effectively incorporates biological constraints into the deep learning framework
- The methodology generalizes across different cognitive stage comparisons (HC vs. PD-EMCI, HC vs. PD-LMCI, PD-EMCI vs. PD-LMCI)

---

## Citation

If you use this code or methodology in your research, please cite the original manuscript:

```bibtex
@article{pdmci2024,
  title={Integrating ROI-Level Structural Biomarkers with Feature-Enhanced Neural Models for PD Cognitive Classification},
  author={[Author Names]},
  journal={[Journal Name]},
  year={2024},
  volume={[Volume]},
  number={[Number]},
  pages={[Pages]},
  doi={[DOI]},
  url={[URL]}
}
```

**Note**: Replace placeholders `[Author Names]`, `[Journal Name]`, etc. with actual publication details once the manuscript is published.

---

## Acknowledgments

- **Data Source**: Parkinson's Progression Markers Initiative (PPMI)
- **Atlas**: Automated Anatomical Labeling (AAL) 90-region parcellation
- **Framework**: Built with PyTorch and Streamlit

---

## Contact & Support

For questions, bug reports, or collaboration inquiries, please contact the authors or open an issue in this repository.

---

## Disclaimer

This software is provided "as is" for academic research purposes. The authors make no warranties regarding the accuracy, completeness, or suitability of this software for any purpose. Users are responsible for ensuring compliance with data usage agreements and ethical guidelines when working with clinical data.

---

**Last Updated**: 2024

