# Week 05 – Ensemble Learning and Shopping Groups

## Project overview
This practical compares ensemble classification models and clustering methods using Python and scikit-learn.

## Contents
- `ensemble_comparison.py` — Decision Tree, Random Forest, AdaBoost and Gradient Boosting on the Iris dataset, evaluated with stratified development folds.
- `shopping_clustering.py` — creates 30 two-dimensional shopping-visit/spending observations, scales the features, compares K-Means, agglomerative hierarchical clustering and DBSCAN, and plots PCA coordinates.
- `walkthrough/walkthrough.py` — a small, self-contained walkthrough reproduction example using explicitly documented sample inputs. **If Sheet 3 provides a different exact code/input example, replace this example with that supplied Sheet 3 material before submission.**
- `reports/` — separate classification and clustering reports.
- `outputs/` — generated plots and recorded outputs.

## Requirements
Python 3.9 or later. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run
From this folder:

```bash
python ensemble_comparison.py
python shopping_clustering.py
python walkthrough/walkthrough.py
```

Generated plots are saved in `outputs/`; text reports are saved in `reports/`.

## Data provenance
- Iris: built-in `sklearn.datasets.load_iris()` dataset.
- Shopping observations: synthetic two-feature data generated in this project with NumPy; no real customer data is used.
- Walkthrough: small illustrative input values defined in `walkthrough/walkthrough.py`, pending replacement/verification against the exact Sheet 3 walkthrough if its supplied code differs.

## Reproducibility
The scripts set fixed random seeds (`RANDOM_STATE = 42`). Clustering parameters are documented in `shopping_clustering.py`.

## Key observations
See `reports/classification_report.txt` and `reports/clustering_observations.txt` after running the scripts. Cluster labels are algorithm-generated groupings only; they do not prove real-world customer categories.
