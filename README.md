# Ozone exceedance flagging: balanced LightGBM vs random forest

Motivation: Automated phytosensing: Ozone exposure classification based on plant electrical signals (2025) argues that plants' electrical responses can be used to classify ozone exposure automatically. Such sensor-based classifiers must flag rare exceedance events reliably, so the choice of classifier and class handling matters. This repository asks a simpler, reproducible question using public data.

**Question:** Can a class-balanced, cross-validated-tuned LightGBM classifier beat a standard random forest at flagging ozone-exceedance days?

**Dataset:** OpenML "ozone-level-8hr" (UCI Ozone Level Detection), a binary exceedance task built from meteorological and ozone-concentration features. This is a stand-in for sensor-based ozone classification, not the plant electrical signal data from the paper, so `same_as_paper` is false.

**Baseline:** a standard random forest with default settings and no class weighting.

**Improved model:** class-balanced LightGBM with a cross-validated search over learning rate, number of leaves and L2 regularisation, plus a decision threshold chosen by cross-validation. Both models share the same stratified split, median imputation, standardisation and seeds. The main metric is F1 on the exceedance class; ROC-AUC and false-positive rate are secondary.

## How to run

```bash
pip install -r requirements.txt
python analysis.py
```

The script downloads the data from OpenML, runs both models, saves `figures/f1_comparison.png`, and finishes in a few minutes on CPU.

## Results

Results are written to `results.json`.

## Reference

This project is motivated by the following paper:

> T Aust, E Buss, F Mohr (2025). *Automated phytosensing: Ozone exposure classification based on plant electrical signals*. 2025 IEEE Symposia on. https://ieeexplore.ieee.org/abstract/document/10995087/

Paper author: Prof. Heiko Hamann, Universität Konstanz (heiko.hamann@uni-konstanz.de)


---
_The code in this repository was drafted with AI assistance and runs automatically on GitHub Actions; results come from the latest run._
