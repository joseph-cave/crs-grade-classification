# CRS grade classification with clinical cytokine data

This repository contains the machine-learning workflow used to classify low-grade (grade 0–1) versus high-grade (grade ≥2) cytokine release syndrome (CRS) from literature-derived clinical T-cell engager (TCE) observations.

The analysis uses seven inputs: analyte concentration, analyte identity, administration route, dosing schedule, TCE format, TCE target pair, and disease indication. The curated dataset contains 947 analyte-level observations: 605 for model development, 152 in a frozen internal holdout, and 190 in a therapy- and source-disjoint external test set. Exact row assignments are recorded in `data/partition_manifest.csv`.

## Repository structure

- `data/`: harmonized analysis workbook and fixed partition manifest
- `notebooks/`: numbered analysis workflow
- `src/`: shared feature engineering, preprocessing, model wrappers, and logistic-regression stability utilities
- `results/models/`: nested-CV fold estimators, final fitted models, preprocessing objects, and model-specific evaluation artifacts
- `results/analysis/`: complete SHAP, model-evaluation, stability, and bootstrap-analysis outputs
- `results/tables/`: compact manuscript tables and cross-notebook handoffs
- `results/figures/`: publication and diagnostic figures (LZW-compressed TIFF only)

## Workflow

Run the notebooks in numerical order:

1. `01_model_development.ipynb` — conventional classifiers and five-model stacked ensemble
2. `02_neural_network.ipynb` — neural-network comparator
3. `03_global_shap.ipynb` — global SHAP analysis, logistic-regression beeswarm, and cross-model ranking heatmap
4. `04_feature_shap_pdp.ipynb` — categorical SHAP distributions and analyte-conditional partial dependence
5. `05_logistic_coefficients.ipynb` — logistic-regression coefficient, context, and identifiability analyses
6. `06_logistic_stability.ipynb` — study-aware logistic-regression stability analyses
7. `07_standardized_profiles.ipynb` — study-cluster bootstrap concentration–CRS probability profiles
8. `08_manuscript_figures.ipynb` — model-performance and dataset figures

All preprocessing is fitted using the 605-row development partition. Classification thresholds are selected from pooled development out-of-fold predictions and then held fixed for holdout evaluation. The external test set is not used for fitting, preprocessing, threshold selection, or recalibration.

The five-model stacked ensemble combines logistic regression, linear discriminant analysis, Extra Trees, support vector classification, and CatBoost using a logistic-regression meta-learner. These models were selected after comparative review of internal and external results, so the ensemble holdout estimates are descriptive.

## Environment

The analysis was developed with Python 3.11.15. Install the specified dependencies with:

```bash
python -m pip install -r requirements.txt
```

The notebooks locate the repository from their own path and do not require machine-specific directory settings. Temporary tuner and bootstrap checkpoints are written to `.cache/` and excluded from version control.

## Output policy

The repository includes the authoritative precomputed results used for the manuscript. For each conventional classifier, these include all 10 outer-fold estimators, fold assignments and metrics, the complete nested-CV result object, optimized parameters, the final fitted estimator, validation curves, and the feature schema. A single shared fitted preprocessor is stored at `results/models/training_preprocessor.joblib`. Neural-network and stacked-ensemble models, locked predictions, SHAP and partial-dependence results, coefficient analyses, stability outputs, and final bootstrap matrices are also included.

The neural-network result object retains all outer-fold assignments, metrics, curves, selected hyperparameters, and training histories. The original workflow did not persist fold-specific neural-network weights; the final fitted Keras model is included.

Notebooks save only the scientific artifacts needed to reproduce or inspect the reported analyses. Runtime histories, temporary checkpoints, redundant preprocessor copies, and exploratory outputs are excluded. Figures are written as LZW-compressed TIFF files, and notebook outputs and execution counts are cleared in the repository copy.
