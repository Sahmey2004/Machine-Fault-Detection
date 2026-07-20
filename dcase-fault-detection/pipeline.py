"""
DCASE 2020 Task 2 — Multi-Machine Fault Detection Pipeline
-----------------------------------------------------------
Features : 40 MFCCs (mean+std), spectral centroid/rolloff/bandwidth (mean+std),
           ZCR (mean+std), RMS (mean+std), 12 chroma means  →  102 features
Models   : Logistic Regression, Random Forest, XGBoost (supervised)
           Isolation Forest (unsupervised baseline)
Machines : fan, pump  (easily extended)
Extras   : SMOTE, SHAP importance per machine, combined results.csv

Split strategy
──────────────
DCASE train folders contain ONLY normal sounds (anomaly-detection protocol).

  Experiment 1 — Random split
    Supervised models : 70/30 stratified split of the labeled test folder.
    Isolation Forest  : trained on all train-folder normals, same 30% eval.

  Experiment 2 — Cross-machine generalisation
    Train: test-folder samples from id_00 + id_02
    Eval : test-folder samples from id_04 + id_06
    IF   : train-folder normals from id_00 + id_02  →  eval on id_04 + id_06
"""

import os
import re
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import shap

# ─── Configuration ────────────────────────────────────────────────────────────

DATA_ROOT   = "dc2020task2"
SR          = 16000
N_MFCC      = 40
N_CHROMA    = 12
RESULTS_CSV = "results.csv"

CM_TRAIN_IDS = {"id_00", "id_02"}   # cross-machine: train IDs
CM_TEST_IDS  = {"id_04", "id_06"}   # cross-machine: eval  IDs

FEATURE_NAMES = (
    [f"mfcc_{i}_mean" for i in range(N_MFCC)] +
    [f"mfcc_{i}_std"  for i in range(N_MFCC)] +
    ["centroid_mean", "centroid_std",
     "rolloff_mean",  "rolloff_std",
     "bandwidth_mean","bandwidth_std",
     "zcr_mean",      "zcr_std",
     "rms_mean",      "rms_std"] +
    [f"chroma_{i}_mean" for i in range(N_CHROMA)]
)
assert len(FEATURE_NAMES) == 102, f"Expected 102, got {len(FEATURE_NAMES)}"


# ─── Feature Extraction ───────────────────────────────────────────────────────

def extract_features(path: str) -> np.ndarray:
    y, sr = librosa.load(path, sr=SR, mono=True)
    mfcc      = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    centroid  = librosa.feature.spectral_centroid(y=y, sr=sr)
    rolloff   = librosa.feature.spectral_rolloff(y=y, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    zcr       = librosa.feature.zero_crossing_rate(y)
    rms       = librosa.feature.rms(y=y)
    chroma    = librosa.feature.chroma_stft(y=y, sr=sr, n_chroma=N_CHROMA)
    return np.concatenate([
        mfcc.mean(axis=1), mfcc.std(axis=1),
        centroid.mean(axis=1),  centroid.std(axis=1),
        rolloff.mean(axis=1),   rolloff.std(axis=1),
        bandwidth.mean(axis=1), bandwidth.std(axis=1),
        zcr.mean(axis=1),       zcr.std(axis=1),
        rms.mean(axis=1),       rms.std(axis=1),
        chroma.mean(axis=1),
    ])


def parse_meta(filename: str):
    base  = os.path.basename(filename)
    label = 0 if base.startswith("normal") else 1
    m     = re.search(r"id_(\d+)", base)
    mid   = f"id_{m.group(1)}" if m else "unknown"
    return label, mid


def load_dir(directory: str, desc: str):
    paths = sorted(
        os.path.join(directory, f)
        for f in os.listdir(directory) if f.endswith(".wav")
    )
    feats, labels, mids = [], [], []
    errors = 0
    for p in tqdm(paths, desc=desc, unit="file"):
        try:
            feats.append(extract_features(p))
            lbl, mid = parse_meta(p)
            labels.append(lbl)
            mids.append(mid)
        except Exception as e:
            errors += 1
            print(f"\n  [WARN] Skipped {os.path.basename(p)}: {e}")
    if errors:
        print(f"  [{errors} file(s) skipped]")
    return np.array(feats), np.array(labels), np.array(mids)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def evaluate(name, y_true, y_pred, y_prob) -> dict:
    return {
        "Model":      name,
        "AUC-ROC":    round(roc_auc_score(y_true, y_prob), 4),
        "Macro F1":   round(f1_score(y_true, y_pred, average="macro",  zero_division=0), 4),
        "Anomaly F1": round(f1_score(y_true, y_pred, pos_label=1,      zero_division=0), 4),
    }


def train_eval_supervised(X_tr, y_tr, X_te, y_te):
    """SMOTE → scale → fit LR / RF / XGB.

    Returns
    -------
    results   : list of metric dicts
    models    : {"lr": ..., "rf": ..., "xgb": ...}
    scaler    : fitted StandardScaler
    X_tr_sc   : scaled (SMOTE-augmented) training data  ← background for SHAP
    y_res     : labels after SMOTE
    X_te_sc   : scaled eval data  ← for SHAP values
    """
    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X_tr, y_tr)

    sc = StandardScaler()
    Xr = sc.fit_transform(X_res)
    Xt = sc.transform(X_te)

    results = []

    lr = LogisticRegression(class_weight="balanced", max_iter=1000,
                            random_state=42, n_jobs=-1)
    lr.fit(Xr, y_res)
    results.append(evaluate("Logistic Regression", y_te,
                             lr.predict(Xt), lr.predict_proba(Xt)[:, 1]))

    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                random_state=42, n_jobs=-1)
    rf.fit(Xr, y_res)
    results.append(evaluate("Random Forest", y_te,
                             rf.predict(Xt), rf.predict_proba(Xt)[:, 1]))

    sp = (y_res == 0).sum() / max((y_res == 1).sum(), 1)
    xm = xgb.XGBClassifier(n_estimators=300, scale_pos_weight=sp,
                             eval_metric="logloss", random_state=42,
                             n_jobs=-1, verbosity=0)
    xm.fit(Xr, y_res)
    results.append(evaluate("XGBoost", y_te,
                             xm.predict(Xt), xm.predict_proba(Xt)[:, 1]))

    return results, {"lr": lr, "rf": rf, "xgb": xm}, sc, Xr, y_res, Xt


def train_eval_isoforest(X_normals_train, X_te, y_te):
    sc = StandardScaler()
    Xn = sc.fit_transform(X_normals_train)
    Xt = sc.transform(X_te)
    iso = IsolationForest(n_estimators=300, contamination="auto",
                          random_state=42, n_jobs=-1)
    iso.fit(Xn)
    scores = -iso.decision_function(Xt)
    pred   = (iso.predict(Xt) == -1).astype(int)
    return evaluate("Isolation Forest (unsup.)", y_te, pred, scores)


def print_table(rows, title=""):
    col_w = [28, 10, 10, 12]
    sep    = "─" * sum(col_w)
    header = (f"{'Model':<{col_w[0]}}{'AUC-ROC':>{col_w[1]}}"
              f"{'Macro F1':>{col_w[2]}}{'Anomaly F1':>{col_w[3]}}")
    if title:
        print(f"\n  {title}\n")
    print(sep)
    print(header)
    print(sep)
    for r in rows:
        print(f"{r['Model']:<{col_w[0]}}{r['AUC-ROC']:>{col_w[1]}}"
              f"{r['Macro F1']:>{col_w[2]}}{r['Anomaly F1']:>{col_w[3]}}")
    print(sep)
    return sep, col_w   # reuse in caller if needed


def save_shap(xgb_model, X_eval_sc, machine):
    fname = f"shap_importance_{machine}.png"
    explainer   = shap.TreeExplainer(xgb_model)
    sv          = explainer.shap_values(X_eval_sc)
    if isinstance(sv, list):
        sv = sv[1]
    mean_abs = np.abs(sv).mean(axis=0)
    top_n    = 20
    idx      = np.argsort(mean_abs)[::-1][:top_n]
    names    = [FEATURE_NAMES[i] for i in idx]
    vals     = mean_abs[idx]
    fig, ax  = plt.subplots(figsize=(9, 6))
    ax.barh(range(top_n), vals[::-1], color="#4C72B0")
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(names[::-1], fontsize=9)
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(f"XGBoost ({machine}) — Top {top_n} Feature Importances (SHAP)")
    plt.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f"  Saved SHAP chart → {fname}")


def shap_top10(model, X_tr_sc, X_te_sc, model_type: str) -> list:
    """
    Compute mean |SHAP| per feature and return top-10 as
    [(feature_name, mean_abs_shap), ...].

    model_type : "tree"   → TreeExplainer  (XGBoost, RF)
                 "linear" → LinearExplainer (Logistic Regression)
    """
    if model_type == "tree":
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_te_sc)
        if isinstance(sv, list):
            sv = sv[1]
    else:
        # LinearExplainer needs background data to centre the explanation
        explainer = shap.LinearExplainer(model, X_tr_sc)
        sv = explainer.shap_values(X_te_sc)
        # binary LR: sv is (n_samples, n_features) already

    mean_abs = np.abs(sv).mean(axis=0)
    top_idx  = np.argsort(mean_abs)[::-1][:10]
    return [(FEATURE_NAMES[i], round(float(mean_abs[i]), 6)) for i in top_idx]


def save_shap_comparison(fan_top10: list, pump_top10: list, out_csv: str):
    """Build and save a side-by-side top-10 SHAP comparison CSV."""
    rows = []
    for rank, ((fn, fv), (pn, pv)) in enumerate(zip(fan_top10, pump_top10), start=1):
        # annotate feature type for readability
        def ftype(name):
            if name.startswith("mfcc"):    return "MFCC"
            if name.startswith("chroma"):  return "Chroma"
            if "centroid" in name:         return "Spectral centroid"
            if "rolloff"  in name:         return "Spectral rolloff"
            if "bandwidth" in name:        return "Spectral bandwidth"
            if "zcr"      in name:         return "ZCR"
            if "rms"      in name:         return "RMS energy"
            return "Other"

        rows.append({
            "Rank":                  rank,
            "Fan_Feature":           fn,
            "Fan_Feature_Type":      ftype(fn),
            "Fan_MeanAbsSHAP":       fv,
            "Pump_Feature":          pn,
            "Pump_Feature_Type":     ftype(pn),
            "Pump_MeanAbsSHAP":      pv,
            "Same_Feature":          fn == pn,
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df


# ─── Per-Machine Pipeline ─────────────────────────────────────────────────────

def run_pipeline(machine: str) -> dict:
    """
    Run both experiments for one machine type.
    Returns {"random_split": [...], "cross_machine": [...]} — lists of result dicts.
    """
    train_dir = os.path.join(DATA_ROOT, machine, "train")
    test_dir  = os.path.join(DATA_ROOT, machine, "test")

    bar_w = 62
    print("\n" + "=" * bar_w)
    print(f"  Machine: {machine.upper()}")
    print("=" * bar_w)

    # ── Load data ──────────────────────────────────────────────────
    print(f"\n  [1/3] Extracting features …")
    X_tr_all, y_tr_all, mid_tr = load_dir(train_dir, f"{machine}/train")
    X_te_all, y_te_all, mid_te = load_dir(test_dir,  f"{machine}/test ")

    print(f"\n  Train folder : {len(y_tr_all):>5} samples | "
          f"normal={(y_tr_all==0).sum()} | anomaly={(y_tr_all==1).sum()}")
    print(f"  Test  folder : {len(y_te_all):>5} samples | "
          f"normal={(y_te_all==0).sum()} | anomaly={(y_te_all==1).sum()}")

    # ── Experiment 1: Random 70/30 split ──────────────────────────
    print(f"\n  [2/3] Experiment 1 — Random split (70/30) …")
    X_sup_tr, X_eval, y_sup_tr, y_eval = train_test_split(
        X_te_all, y_te_all, test_size=0.30, random_state=42, stratify=y_te_all
    )
    print(f"  Supervised train : {len(y_sup_tr)} | "
          f"normal={(y_sup_tr==0).sum()} | anomaly={(y_sup_tr==1).sum()}")
    print(f"  Eval             : {len(y_eval)}  | "
          f"normal={(y_eval==0).sum()} | anomaly={(y_eval==1).sum()}")

    rs_sup, rs_models, _, _, _, X_eval_sc = train_eval_supervised(
        X_sup_tr, y_sup_tr, X_eval, y_eval
    )
    rs_if = train_eval_isoforest(X_tr_all[y_tr_all == 0], X_eval, y_eval)
    rs_all = rs_sup + [rs_if]
    print_table(rs_all, title=f"Results — {machine} | Experiment 1: Random split")

    # SHAP for this machine
    print(f"\n  [SHAP] …")
    save_shap(rs_models["xgb"], X_eval_sc, machine)

    # ── Experiment 2: Cross-machine generalisation ─────────────────
    print(f"\n  [3/3] Experiment 2 — Cross-machine (train:id_00+02, test:id_04+06) …")
    tr_mask = np.isin(mid_te, list(CM_TRAIN_IDS))
    te_mask = np.isin(mid_te, list(CM_TEST_IDS))
    X_cm_tr, y_cm_tr = X_te_all[tr_mask], y_te_all[tr_mask]
    X_cm_te, y_cm_te = X_te_all[te_mask], y_te_all[te_mask]

    print(f"  Supervised train (id_00+02): {len(y_cm_tr)} | "
          f"normal={(y_cm_tr==0).sum()} | anomaly={(y_cm_tr==1).sum()}")
    print(f"  Eval             (id_04+06): {len(y_cm_te)} | "
          f"normal={(y_cm_te==0).sum()} | anomaly={(y_cm_te==1).sum()}")

    cm_sup, cm_models, _, cm_X_tr_sc, _, cm_X_te_sc = train_eval_supervised(
        X_cm_tr, y_cm_tr, X_cm_te, y_cm_te
    )

    if_cm_normals = X_tr_all[np.isin(mid_tr, list(CM_TRAIN_IDS))]
    print(f"  IF train normals (id_00+02): {len(if_cm_normals)}")
    cm_if = train_eval_isoforest(if_cm_normals, X_cm_te, y_cm_te)
    cm_all = cm_sup + [cm_if]
    print_table(cm_all, title=f"Results — {machine} | Experiment 2: Cross-machine")

    # Delta summary
    base = {r["Model"]: r["AUC-ROC"] for r in rs_all}
    print(f"\n  AUC-ROC delta (cross-machine − random split):\n")
    for r in cm_all:
        delta = r["AUC-ROC"] - base.get(r["Model"], 0)
        print(f"    {r['Model']:<28} {delta:+.4f}")

    return {
        "random_split":  rs_all,
        "cross_machine": cm_all,
        "cm_models":     cm_models,    # {"lr": ..., "rf": ..., "xgb": ...}
        "cm_X_tr_sc":    cm_X_tr_sc,   # SMOTE-augmented, scaled train ← SHAP background
        "cm_X_te_sc":    cm_X_te_sc,   # scaled eval ← SHAP values computed here
    }


# ─── Combined Comparison Table ────────────────────────────────────────────────

def print_comparison(all_results: dict):
    """
    all_results = {
        "fan":  {"random_split": [...], "cross_machine": [...]},
        "pump": {"random_split": [...], "cross_machine": [...]},
    }
    Prints a side-by-side AUC-ROC table across machines and experiments.
    """
    machines = list(all_results.keys())

    # collect AUCs keyed by model
    def auc_map(rows):
        return {r["Model"]: r["AUC-ROC"] for r in rows}

    models = [r["Model"] for r in next(iter(all_results.values()))["random_split"]]

    print("\n" + "=" * 78)
    print("  COMBINED COMPARISON — AUC-ROC")
    print("=" * 78)

    # Header
    mw = 28   # model column width
    cw = 11   # each value column width
    header_parts = [f"{'Model':<{mw}}"]
    for m in machines:
        header_parts.append(f"{m+' rand':>{cw}}")
        header_parts.append(f"{m+' x-mach':>{cw}}")
    print("─" * (mw + cw * len(machines) * 2))
    print("".join(header_parts))
    print("─" * (mw + cw * len(machines) * 2))

    for model in models:
        row = f"{model:<{mw}}"
        for m in machines:
            rs_auc = auc_map(all_results[m]["random_split"]).get(model, float("nan"))
            cm_auc = auc_map(all_results[m]["cross_machine"]).get(model, float("nan"))
            row += f"{rs_auc:>{cw}.4f}{cm_auc:>{cw}.4f}"
        print(row)

    print("─" * (mw + cw * len(machines) * 2))
    print(f"\n  {'rand'   } = random 70/30 split")
    print(f"  {'x-mach' } = cross-machine: train id_00+02, test id_04+06")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    machines = ["fan", "pump"]
    all_results = {}

    for machine in machines:
        all_results[machine] = run_pipeline(machine)

    # Combined comparison
    print_comparison(all_results)

    # ── Cross-machine SHAP comparison ─────────────────────────────
    # Fan  cross-machine → XGBoost  (best generaliser on fan)
    # Pump cross-machine → Logistic Regression (best generaliser on pump)
    SHAP_CMP_CSV = "shap_crossmachine_comparison.csv"
    print("\n" + "=" * 62)
    print("  Cross-Machine SHAP: Fan XGB vs Pump LR — Top 10 Features")
    print("=" * 62)

    print("\n  Computing SHAP for Fan cross-machine XGBoost …")
    fan_top10 = shap_top10(
        all_results["fan"]["cm_models"]["xgb"],
        all_results["fan"]["cm_X_tr_sc"],
        all_results["fan"]["cm_X_te_sc"],
        model_type="tree",
    )

    print("  Computing SHAP for Pump cross-machine Logistic Regression …")
    pump_top10 = shap_top10(
        all_results["pump"]["cm_models"]["lr"],
        all_results["pump"]["cm_X_tr_sc"],
        all_results["pump"]["cm_X_te_sc"],
        model_type="linear",
    )

    df_cmp = save_shap_comparison(fan_top10, pump_top10, SHAP_CMP_CSV)

    # Pretty-print the comparison table
    cw = [5, 26, 18, 10, 26, 18, 10, 6]
    hdr = (f"{'Rank':>{cw[0]}}  {'Fan Feature':<{cw[1]}}{'Fan Type':<{cw[2]}}"
           f"{'SHAP':>{cw[3]}}  {'Pump Feature':<{cw[4]}}{'Pump Type':<{cw[5]}}"
           f"{'SHAP':>{cw[6]}}  {'Same?':>{cw[7]}}")
    sep = "─" * len(hdr)
    print(f"\n{sep}")
    print(hdr)
    print(sep)
    for _, row in df_cmp.iterrows():
        same = "yes" if row["Same_Feature"] else ""
        print(
            f"{int(row['Rank']):>{cw[0]}}  "
            f"{row['Fan_Feature']:<{cw[1]}}{row['Fan_Feature_Type']:<{cw[2]}}"
            f"{row['Fan_MeanAbsSHAP']:>{cw[3]}.4f}  "
            f"{row['Pump_Feature']:<{cw[4]}}{row['Pump_Feature_Type']:<{cw[5]}}"
            f"{row['Pump_MeanAbsSHAP']:>{cw[6]}.4f}  "
            f"{same:>{cw[7]}}"
        )
    print(sep)

    # Overlap summary
    fan_set  = {f for f, _ in fan_top10}
    pump_set = {f for f, _ in pump_top10}
    overlap  = fan_set & pump_set
    print(f"\n  Features in both top-10s: {len(overlap)}/10")
    if overlap:
        for f in sorted(overlap):
            print(f"    • {f}")

    print(f"\n  Saved → {SHAP_CMP_CSV}")

    # Save combined CSV
    RESULT_KEYS = ("random_split", "cross_machine")
    rows = []
    for machine, exps in all_results.items():
        for exp_name in RESULT_KEYS:
            for r in exps[exp_name]:
                rows.append({
                    "Machine":    machine,
                    "Experiment": exp_name,
                    "Model":      r["Model"],
                    "AUC-ROC":    r["AUC-ROC"],
                    "Macro F1":   r["Macro F1"],
                    "Anomaly F1": r["Anomaly F1"],
                })
    pd.DataFrame(rows).to_csv(RESULTS_CSV, index=False)
    print(f"\n  Saved combined results → {RESULTS_CSV}")
    print("\n  Done.\n")


if __name__ == "__main__":
    main()
