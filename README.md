# Histopathology Machine Learning Analysis for Tumor Response Prediction

This repository contains code and data for analyzing histopathology images to predict immune checkpoint inhibition response (ORR - Objective Response Rate) of melanoma H&E stained samples using Multiple Instance Learning (MIL) models, specifically CLAM (Clustering-constrained Attention Multiple Instance Learning) and Attention MIL.

## Project Structure

### Data (`data/`)

The `data/` directory contains processed data from pre-treatment metastatic samples, organized by feature extractor.

- `metastasis_20x_tumor_only/`
  - `uni2/` (best performing feature extractor): Subdirectory for UNI v2 features.
    - `clam_sb/` and `attention_mil/`: Model types.
      - `outer_fold1/` to `outer_fold11/`: Cross-validation folds.
        - Model directories (e.g., `00001-clam_sb/`): Contain trained model checkpoints and results.
        - `slide_manifest.csv`: Metadata for slides in the fold, including slide IDs, labels, and paths.
        - `predictions.parquet`: Model predictions for test slides, with columns: slide, y_true, y_pred0, y_pred1.
        - `mil_params.json`: Model hyperparameters and training configuration.
    - `annotations.csv`: Processed annotations with patient IDs, therapy types, ORR labels.


### Scripts (`scripts/`)

Jupyter notebooks and Python scripts for data preprocessing, model evaluation, and analysis.

- `01_nested_cross_validation.py`: Script for performing nested cross-validation on the MIL models.

- `02_calibration_AUC.ipynb`: Notebook for calibration curves and AUC analysis.
  - Loads predictions from parquet files.
  - Merges with annotations for therapy filtering.
  - Computes bootstrap AUC with confidence intervals.
  - Plots calibration curves and ROC curves.

## Dependencies

- Python 3.8+
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- PyTorch
- pathlib
- statsmodels (for calibration)
- Jupyter Notebook

Install via pip:
```
pip install pandas numpy scikit-learn matplotlib seaborn torch statsmodels jupyter
```

## Usage

1. **Analysis**:
   - Run `02_calibration_AUC_metastasis.ipynb` for performance metrics and plots.

## To use the code to run experiments

1. **Model Training/Evaluation**:
   - Use `01_nested_cross_validation.py` for training models with nested CV.