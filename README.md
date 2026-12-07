# Residential energy use and heating adoption

**Estimate residential energy use and heating adoption from building and area characteristics.**

[Run the notebook](#run-the-notebook) · [Prediction file](#included-predictions) · [Evaluation](#main-results)

## Workflow

The notebook predicts baseline outcomes with Ridge regression, then uses XGBoost and a shared neural network to model corrections. It writes one row per test observation with gas use, electricity use, gas energy intensity, clean-building share, and electric-heating adoption.

## Example walkthrough

Use `QUICK_RUN = True` for a first pass. The notebook uses 1,600 training rows and writes predictions for 300 test rows. Open `outputs/predictions.csv` to check the IDs and five target columns before trying the full configuration.

## Targets and model

| Prediction | Unit |
| --- | --- |
| Annual gas consumption | kWh/year |
| Annual electricity consumption | kWh/year |
| Gas energy use intensity (EUI) | kWh per square meter of floor area |
| Clean-building share | Percent |
| Electric-heating adoption | Percent |

A multi-output Ridge regression estimates broad trends. Five XGBoost models and a shared neural network learn corrections using building features and residual patterns within subzones and nearby subzone codes. Training rows receive spatial features calculated from other folds. The gas estimate combines direct predictions with estimates obtained by multiplying predicted EUI by floor area.

## Run the notebook

1. Place `Residential_Energy_Model.ipynb` beside a `data` folder containing `train.csv` and `test.csv`. Alternatively, set the `DATA_DIR` environment variable to the directory containing both files.
2. In your Python environment, install the dependencies and launch Jupyter.

   ```sh
   python -m pip install jupyterlab numpy pandas scikit-learn "xgboost>=2.0" torch
   python -m jupyterlab Residential_Energy_Model.ipynb
   ```

3. For a first run, set `QUICK_RUN = True` in the configuration cell and run all cells in order. This CPU check uses 1,600 training rows and 300 prediction rows. Set it back to `False` and restart the kernel for the full fit. The full configuration uses 1,800 trees per target and averages five neural fits. A CUDA-capable environment accelerates training. PyTorch is optional for the tree-only path.
4. Find the results in `outputs/predictions.csv`, or set `OUT_DIR` to choose a different folder. Each row contains the original ID followed by five predictions in input order. Each run writes to the same filename.

## Included predictions

The included `predictions.csv` contains one row for each of the 183,987 observations in `test.csv`. The IDs match the test file in the same order, and the five prediction columns use the target names from `train.csv`. All predictions are finite. Energy values are nonnegative, and both percentage targets fall between 0 and 100.

## Main results

The original full-data random five-fold evaluation measured each target's RMSE relative to its training reference standard deviation, then averaged the five normalized errors. Lower is better. Before clipping predictions to their physical bounds, the ensemble scored **0.26180**, compared with **0.26546** for XGBoost alone.

| Target | Selected model | Normalized RMSE |
| --- | --- | ---: |
| Gas | Tree and neural blend | 0.2520 |
| Electricity | Tree and neural blend | 0.3211 |
| Gas EUI | Tree and neural blend | 0.6621 |
| Clean-building share | XGBoost | 0.0202 |
| Heating adoption | XGBoost | 0.0536 |

Gas intensity was the hardest outcome to predict. Geographic overlap matters when interpreting these results: 91.86% of prediction rows belong to subzones seen during training. Performance in new regions requires evaluation with whole zones held out.

The notebook's optional validation cell runs a smaller, single-fold tree diagnostic. The [project report](Residential_Energy_Report.pdf) documents the full historical experiments, spatial validation, and feature interpretation.
