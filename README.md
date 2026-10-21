# Ozone exceedance: balanced LightGBM vs random forest

## Question
Can a class-balanced, CV-tuned LightGBM classifier beat a standard random forest at flagging
ozone-exceedance days on the Ozone Level Detection (8hr) dataset?

## Data
- Primary source: OpenML dataset 1487 (ozone-level-8hr), https://www.openml.org/d/1487
- Fallback (used when openml.org is unreachable and no cache exists): the same dataset from the
  UCI repository, id 172, via `ucimlrepo`.
- Files are cached in `data/` after the first successful download and reused afterwards.

## Method
- Stratified 75/25 train/test split, fixed seed 42.
- Median imputation and standardisation fitted on training data only.
- Baseline: default random forest (no class weighting), threshold 0.5.
- Improved: class-balanced LightGBM, 5-fold stratified CV grid search over learning rate,
  `num_leaves` and `reg_lambda` (scored by F1), with a decision threshold chosen by maximising F1
  on out-of-fold training predictions.
- Model seeds 42, 43, 44; the test set is used only for the final evaluation.
- Main metric: F1 on the exceedance class (higher is better). ROC-AUC and false-positive rate are
  reported as secondary metrics.

## Running
```
pip install -r requirements.txt
python analysis.py
```
Outputs: `results.json` and `figures/f1_comparison.png`.

## Notes
This is a stand-in dataset, not the motivating paper's data, and the paper's model is not used.
Test positives are few, so test F1 is noisy. The reported standard deviation covers model seeds
only, not split variance.

## Reference

This project is motivated by the following paper:

> T Aust, E Buss, F Mohr (2025). *Automated phytosensing: Ozone exposure classification based on plant electrical signals*. 2025 IEEE Symposia on. https://ieeexplore.ieee.org/abstract/document/10995087/

Paper author: Prof. Heiko Hamann, Universität Konstanz (heiko.hamann@uni-konstanz.de)


---
_The code in this repository was drafted with AI assistance and runs automatically on GitHub Actions; results come from the latest run._
