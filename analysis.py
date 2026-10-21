"""Baseline random forest vs class-balanced, CV-tuned LightGBM (with CV-chosen threshold)
on the Ozone Level Detection dataset (8-hour peak, OpenML ID 1487 / UCI ID 172).
Writes results.json and figures/. Falls back to the UCI copy of the same dataset when
openml.org is unreachable and no local cache exists."""
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from lightgbm import LGBMClassifier
from scipy.io import arff
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
SEEDS = [42, 43, 44]          # model seeds; the data split always uses SEED
DATA_ID = 1487                # OpenML id (primary source)
UCI_ID = 172                  # UCI id of the same Ozone Level Detection (8hr) data (fallback source)
META_URL = f"https://www.openml.org/api/v1/json/data/{DATA_ID}"
SOURCE_URL = f"https://www.openml.org/d/{DATA_ID}"
UCI_SOURCE_URL = f"https://archive.ics.uci.edu/dataset/{UCI_ID}"
TIMEOUT = 30
CACHE_DIR = "data"            # local copy of the dataset files; reused on later runs
CACHE_ARFF = os.path.join(CACHE_DIR, f"openml_{DATA_ID}.arff")
CACHE_META = os.path.join(CACHE_DIR, f"openml_{DATA_ID}_meta.json")
CACHE_UCI_X = os.path.join(CACHE_DIR, f"uci_{UCI_ID}_X.csv")
CACHE_UCI_Y = os.path.join(CACHE_DIR, f"uci_{UCI_ID}_y.csv")


def get(url, retries=3):
    """HTTP GET with timeout, retry + exponential backoff on 429/5xx and network errors."""
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=TIMEOUT)
            if r.status_code == 429 or r.status_code >= 500:
                print(f"HTTP {r.status_code} for {url}; retrying")
            else:
                r.raise_for_status()
                return r
        except requests.RequestException as e:
            print(f"Request error ({e}); retrying")
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Giving up on {url} after {retries} attempts")


def load_openml():
    """Load OpenML dataset 1487 from the local cache, or download and cache it."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    if os.path.exists(CACHE_ARFF) and os.path.exists(CACHE_META):
        print(f"Using cached OpenML files in {CACHE_DIR}/")
        with open(CACHE_META, encoding="utf-8") as f:
            desc = json.load(f)
    else:
        desc = get(META_URL).json()["data_set_description"]
        print(f"Downloading '{desc['name']}' (file_id={desc['file_id']}) ...")
        raw = get(f"https://www.openml.org/data/v1/download/{desc['file_id']}")
        with open(CACHE_ARFF, "wb") as f:      # ARFF first, metadata last: meta marks a complete cache
            f.write(raw.content)
        with open(CACHE_META, "w", encoding="utf-8") as f:
            json.dump(desc, f)
    target = desc["default_target_attribute"]
    data, _ = arff.loadarff(CACHE_ARFF)    # '?' entries become NaN for numeric attributes
    df = pd.DataFrame(data)
    dec = lambda v: v.decode() if isinstance(v, bytes) else v
    y = np.array([int(dec(v)) for v in df.pop(target)])
    X = df.astype(float)
    return desc["name"], X, y, SOURCE_URL


def load_uci():
    """Load the same dataset from the UCI repository (via ucimlrepo), with a local CSV cache."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    if os.path.exists(CACHE_UCI_X) and os.path.exists(CACHE_UCI_Y):
        print(f"Using cached UCI files in {CACHE_DIR}/")
        X = pd.read_csv(CACHE_UCI_X)
        y = pd.read_csv(CACHE_UCI_Y).iloc[:, 0]
    else:
        try:
            from ucimlrepo import fetch_ucirepo
            ds = fetch_ucirepo(id=UCI_ID)
        except Exception as e:
            raise RuntimeError(f"UCI download failed ({e})")
        X = ds.data.features.copy()
        y = ds.data.targets.iloc[:, 0].copy()
        X.to_csv(CACHE_UCI_X, index=False)
        pd.DataFrame({"target": y}).to_csv(CACHE_UCI_Y, index=False)
    X = X.apply(pd.to_numeric, errors="coerce").astype(float)
    y = np.array([int(round(float(v))) for v in y])
    return "Ozone Level Detection (8hr, UCI id 172)", X, y, UCI_SOURCE_URL


def load_ozone():
    """Return dataset name, numeric features X, 0/1 target y and source URL.
    Tries OpenML first (cache-aware), then the UCI copy of the same dataset."""
    try:
        return load_openml()
    except RuntimeError as e_oml:
        print(f"OpenML unavailable ({e_oml}); trying UCI copy of the same dataset")
    try:
        return load_uci()
    except RuntimeError as e_uci:
        raise RuntimeError(f"OpenML and UCI both unavailable: {e_oml}; {e_uci}")


def evaluate(model, X_te, y_te, threshold):
    """Test-set F1 (main), ROC-AUC and false-positive rate (secondary)."""
    p = model.predict_proba(X_te)[:, 1]
    pred = (p > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()
    return {"f1": f1_score(y_te, pred), "roc_auc": roc_auc_score(y_te, p), "fpr": fp / (fp + tn)}


def best_threshold(y, p):
    """Pick the probability threshold that maximises F1 on out-of-fold training predictions."""
    grid = np.linspace(0.05, 0.95, 91)
    f1s = [f1_score(y, (p > t).astype(int)) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def fit_baseline(X_tr, y_tr, seed):
    """Standard random forest, default settings, no class weighting."""
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         RandomForestClassifier(class_weight=None, random_state=seed, n_jobs=-1))
    return pipe.fit(X_tr, y_tr)


def fit_improved(X_tr, y_tr, seed):
    """Class-balanced LightGBM, small CV grid search on training data (F1), CV-chosen threshold."""
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LGBMClassifier(class_weight="balanced", n_estimators=300,
                                        random_state=seed, verbose=-1, n_jobs=-1))
    grid = {"lgbmclassifier__learning_rate": [0.03, 0.1],
            "lgbmclassifier__num_leaves": [7, 15, 31],
            "lgbmclassifier__reg_lambda": [0.0, 1.0, 10.0]}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    search = GridSearchCV(pipe, grid, scoring="f1", cv=cv, n_jobs=-1).fit(X_tr, y_tr)
    oof = cross_val_predict(search.best_estimator_, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    return search.best_estimator_, best_threshold(y_tr, oof), search.best_params_


def main():
    try:
        name, X, y, source_url = load_ozone()
    except RuntimeError as e:
        sys.exit(f"Could not load dataset: {e}. Re-run once openml.org or archive.ics.uci.edu is reachable; "
                 f"after one successful run the files in {CACHE_DIR}/ are reused.")
    print(f"Rows={len(y)}, features={X.shape[1]}, positive rate={y.mean():.3f}")
    if len(np.unique(y)) < 2:
        sys.exit("Target has a single class; cannot produce meaningful metrics")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    print(f"Train={len(y_tr)}, test={len(y_te)}")

    keys = ["f1", "roc_auc", "fpr"]
    base = {k: [] for k in keys}
    imp = {k: [] for k in keys}
    for s in SEEDS:
        print(f"Seed {s}: fitting baseline random forest ...")
        rb = evaluate(fit_baseline(X_tr, y_tr, s), X_te, y_te, threshold=0.5)
        print(f"Seed {s}: tuning class-balanced LightGBM by cross-validation ...")
        model, thr, params = fit_improved(X_tr, y_tr, s)
        ri = evaluate(model, X_te, y_te, threshold=thr)
        print(f"  best params={params}, CV threshold={thr:.2f}")
        print(f"  test F1: baseline={rb['f1']:.4f}, improved={ri['f1']:.4f}")
        for k in keys:
            base[k].append(rb[k])
            imp[k].append(ri[k])

    bm = {k: float(np.mean(v)) for k, v in base.items()}
    im = {k: float(np.mean(v)) for k, v in imp.items()}
    bs = {k: float(np.std(v)) for k, v in base.items()}
    is_ = {k: float(np.std(v)) for k, v in imp.items()}
    if not all(np.isfinite(list(bm.values()) + list(im.values()))):
        sys.exit("Non-finite metrics; failing")

    metrics = {
        "baseline_score": bm["f1"], "improved_score": im["f1"],
        "improvement": im["f1"] - bm["f1"],
        "baseline_score_std": bs["f1"], "improved_score_std": is_["f1"],
        "baseline_f1": bm["f1"], "improved_f1": im["f1"],
        "baseline_roc_auc": bm["roc_auc"], "improved_roc_auc": im["roc_auc"],
        "baseline_fpr": bm["fpr"], "improved_fpr": im["fpr"],
    }

    os.makedirs("figures", exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(["Baseline RF", "Balanced LightGBM"], [bm["f1"], im["f1"]],
           yerr=[bs["f1"], is_["f1"]], capsize=6, color=["grey", "tab:blue"])
    ax.set_ylabel("Test F1 (exceedance class)")
    ax.set_title("Mean over model seeds (error bars = std)")
    fig.tight_layout()
    fig.savefig(os.path.join("figures", "f1_comparison.png"), dpi=120)

    results = {
        "question": "Can a class-balanced, CV-tuned LightGBM classifier beat a standard random forest "
                    "at flagging ozone-exceedance days on the Ozone Level Detection (8hr) dataset?",
        "method": "Stratified 75/25 split (fixed seed); median imputation and standardisation fit on "
                  "training data; baseline = default random forest; improved = class-balanced LightGBM "
                  "with cross-validated grid search and CV-chosen decision threshold; "
                  "same split and preprocessing for both; model seeds 42-44.",
        "dataset": {
            "name": name, "source_url": source_url, "n_rows": int(len(y)),
            "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
            "same_as_paper": False, "baseline_is_papers_method": False,
        },
        "metric_name": "F1 on positive (exceedance) class",
        "higher_is_better": True,
        "baseline": "Random forest classifier, default settings, class_weight=None.",
        "improved": "Class-balanced LightGBM (class_weight='balanced') with 5-fold CV grid search over "
                    "learning rate, num_leaves and L2 regularisation (scored by F1), plus a decision "
                    "threshold chosen by maximising F1 on out-of-fold training predictions.",
        "metrics": metrics,
        "notes": "Stand-in dataset: the ozone 8-hour peak data is not the plant electrical-signal data of the "
                 "motivating paper, and the paper's own model is not used. The data is loaded from OpenML "
                 "(ID 1487) when reachable, otherwise from the UCI repository copy of the same dataset (ID 172) "
                 "via ucimlrepo; the cached files in data/ are reused on later runs. "
                 "Only model seeds vary; the train/test split is fixed. Test positives are few and the class "
                 "imbalance is severe, so test F1 is noisy; the std over seeds reflects model randomness only, "
                 "not split variance. The threshold is tuned on training CV data only, never on the test set.",
    }
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("Wrote results.json and figures/f1_comparison.png")


if __name__ == "__main__":
    main()
