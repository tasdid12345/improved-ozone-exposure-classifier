# Improved ozone exposure classifier

Question: can a class-balanced, CV-tuned LightGBM classifier beat a standard random forest at flagging ozone-exceedance days on the OpenML ozone-level-8hr dataset (ID 1487)?

Run:

    pip install -r requirements.txt
    python analysis.py

The script writes `results.json` and `figures/f1_comparison.png`.

Method: stratified 75/25 split with seed 42; median imputation and standardisation are fit on training data only. The baseline is a default random forest. The improved model is a class-balanced LightGBM with a 5-fold CV grid search (scored by F1) and a decision threshold chosen on out-of-fold training predictions. Results are averaged over model seeds 42-44.

Data: the OpenML ARFF file and its metadata are downloaded on the first run and cached in `data/`. Later runs reuse the cache and do not need network access.

## Reference

This project is motivated by the following paper:

> T Aust, E Buss, F Mohr (2025). *Automated phytosensing: Ozone exposure classification based on plant electrical signals*. 2025 IEEE Symposia on. https://ieeexplore.ieee.org/abstract/document/10995087/

Paper author: Prof. Heiko Hamann, Universität Konstanz (heiko.hamann@uni-konstanz.de)


---
_The code in this repository was drafted with AI assistance and runs automatically on GitHub Actions; results come from the latest run._
