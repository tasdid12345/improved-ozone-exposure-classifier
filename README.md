# Ozone level detection: random forest vs class-balanced LightGBM

Question: can a class-balanced, cross-validation-tuned LightGBM classifier beat a standard
random forest at flagging ozone-exceedance days?

## Running

```
pip install -r requirements.txt
python analysis.py
```

The script first tries OpenML (ID 1487). If openml.org is unreachable it falls back to the
UCI copy of the same 8-hour ozone dataset (ID 172) through `ucimlrepo`. Once OpenML has been
downloaded successfully, the files in `data/` are reused on later runs.

## Outputs

- `results.json`: metrics for the baseline and improved models (mean over model seeds 42-44),
  including the data source actually used.
- `figures/f1_comparison.png`: bar chart of test F1 with std error bars.

## Method

- Fixed stratified 75/25 train/test split (seed 42).
- Baseline: default random forest, no class weighting, threshold 0.5.
- Improved: class-balanced LightGBM, 5-fold CV grid search on the training set (F1), with a
  decision threshold chosen on out-of-fold training predictions.
- The test set is used only for the final evaluation.

## Reference

This project is motivated by the following paper:

> T Aust, E Buss, F Mohr (2025). *Automated phytosensing: Ozone exposure classification based on plant electrical signals*. 2025 IEEE Symposia on. https://ieeexplore.ieee.org/abstract/document/10995087/

Paper author: Prof. Heiko Hamann, Universität Konstanz (heiko.hamann@uni-konstanz.de)


---
_The code in this repository was drafted with AI assistance and runs automatically on GitHub Actions; results come from the latest run._
