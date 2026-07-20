"""
generate_charts.py
------------------
Generates all 8 report charts for the DCASE 2020 fan/pump project.

Features are loaded from features_cache/ if available; otherwise extracted
once from disk and saved as .npy files for future runs.

Outputs
-------
  report_charts/01_class_imbalance.png
  report_charts/02_mfcc_violin_fan.png
  report_charts/03_roc_fan.png
  report_charts/03_roc_pump.png
  report_charts/04_confusion_fan.png
  report_charts/04_confusion_pump.png
  report_charts/05_crossmachine_fan.png
  report_charts/05_crossmachine_pump.png
  report_charts/06_shap_beeswarm_fan.png
  report_charts/07_pvalues_features.png
  report_charts/08_crossval_results.png
  feature_pvalues.csv
  crossval_results.csv
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb
import shap

# Import shared constants and helpers from pipeline.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import (
    load_dir, FEATURE_NAMES, DATA_ROOT, CM_TRAIN_IDS, CM_TEST_IDS
)

# ─── Directories & palette ────────────────────────────────────────────────────

CACHE_DIR  = "features_cache"
CHARTS_DIR = "report_charts"
os.makedirs(CACHE_DIR,  exist_ok=True)
os.makedirs(CHARTS_DIR, exist_ok=True)

BLUE  = "#4878CF"
RED   = "#D65F5F"
GREEN = "#59A14F"

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})


# ─── Feature cache ────────────────────────────────────────────────────────────

def load_or_extract(machine: str):
    """Return (X_tr, y_tr, mid_tr, X_te, y_te, mid_te) from cache or fresh extraction."""
    def cache_path(split, suffix):
        return os.path.join(CACHE_DIR, f"{machine}_{split}_{suffix}.npy")

    def try_load(split):
        X   = np.load(cache_path(split, "X"))
        y   = np.load(cache_path(split, "y"))
        mid = np.load(cache_path(split, "mid"), allow_pickle=True)
        return X, y, mid

    def extract_save(split):
        folder = os.path.join(DATA_ROOT, machine, split)
        print(f"    Extracting {machine}/{split} …")
        X, y, mid = load_dir(folder, f"{machine}/{split}")
        np.save(cache_path(split, "X"),   X)
        np.save(cache_path(split, "y"),   y)
        np.save(cache_path(split, "mid"), np.array(mid))
        return X, y, mid

    for split in ("train", "test"):
        all_exist = all(os.path.exists(cache_path(split, s)) for s in ("X", "y", "mid"))
        if all_exist:
            print(f"    Loading {machine}/{split} from cache …")

    X_tr, y_tr, mid_tr = (try_load("train")  if all(os.path.exists(cache_path("train",  s)) for s in ("X","y","mid"))
                           else extract_save("train"))
    X_te, y_te, mid_te = (try_load("test")   if all(os.path.exists(cache_path("test",   s)) for s in ("X","y","mid"))
                           else extract_save("test"))
    return X_tr, y_tr, mid_tr, X_te, y_te, mid_te


# ─── Model helpers ────────────────────────────────────────────────────────────

def fit_random_split(X_te, y_te):
    """
    70/30 stratified split → SMOTE → StandardScaler → LR / RF / XGB.
    Returns (models, X_tr_sc, y_res, X_ev_sc, y_ev, probs, preds).
    """
    X_tr, X_ev, y_tr, y_ev = train_test_split(
        X_te, y_te, test_size=0.30, random_state=42, stratify=y_te
    )
    X_res, y_res = SMOTE(random_state=42).fit_resample(X_tr, y_tr)
    sc    = StandardScaler()
    Xr_sc = sc.fit_transform(X_res)
    Xev   = sc.transform(X_ev)

    models, probs, preds = {}, {}, {}

    lr = LogisticRegression(class_weight="balanced", max_iter=1000,
                            random_state=42, n_jobs=-1)
    lr.fit(Xr_sc, y_res)
    models["lr"] = lr;  probs["lr"] = lr.predict_proba(Xev)[:, 1]
    preds["lr"]  = lr.predict(Xev)

    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                random_state=42, n_jobs=-1)
    rf.fit(Xr_sc, y_res)
    models["rf"] = rf;  probs["rf"] = rf.predict_proba(Xev)[:, 1]
    preds["rf"]  = rf.predict(Xev)

    sp = (y_res == 0).sum() / max((y_res == 1).sum(), 1)
    xm = xgb.XGBClassifier(n_estimators=300, scale_pos_weight=sp,
                            eval_metric="logloss", random_state=42,
                            n_jobs=-1, verbosity=0)
    xm.fit(Xr_sc, y_res)
    models["xgb"] = xm; probs["xgb"] = xm.predict_proba(Xev)[:, 1]
    preds["xgb"]  = xm.predict(Xev)

    return models, Xr_sc, y_res, Xev, y_ev, probs, preds


def fit_crossmachine_xgb(X_te, y_te, mid_te):
    """
    Cross-machine split (id_00+02 → id_04+06) → SMOTE → scale → XGBoost.
    Returns (xgb_model, X_tr_sc, X_te_sc, y_te_cm).
    """
    tr_m = np.isin(mid_te, list(CM_TRAIN_IDS))
    te_m = np.isin(mid_te, list(CM_TEST_IDS))
    X_cm_tr, y_cm_tr = X_te[tr_m], y_te[tr_m]
    X_cm_te, y_cm_te = X_te[te_m], y_te[te_m]

    X_res, y_res = SMOTE(random_state=42).fit_resample(X_cm_tr, y_cm_tr)
    sc    = StandardScaler()
    Xr_sc = sc.fit_transform(X_res)
    Xte   = sc.transform(X_cm_te)

    sp = (y_res == 0).sum() / max((y_res == 1).sum(), 1)
    xm = xgb.XGBClassifier(n_estimators=300, scale_pos_weight=sp,
                            eval_metric="logloss", random_state=42,
                            n_jobs=-1, verbosity=0)
    xm.fit(Xr_sc, y_res)
    return xm, Xr_sc, Xte, y_cm_te


# ─── Chart 1: Class distribution ─────────────────────────────────────────────

def chart1_class_imbalance(y_te_fan, y_te_pump):
    fan_n,  fan_a  = int((y_te_fan  == 0).sum()), int((y_te_fan  == 1).sum())
    pump_n, pump_a = int((y_te_pump == 0).sum()), int((y_te_pump == 1).sum())

    machines  = ["Fan", "Pump"]
    normals   = [fan_n,  pump_n]
    anomalies = [fan_a,  pump_a]
    x, w = np.arange(2), 0.35

    fig, ax = plt.subplots(figsize=(7, 5))
    bars_n = ax.bar(x - w/2, normals,   w, color=BLUE, label="Normal",  zorder=3)
    bars_a = ax.bar(x + w/2, anomalies, w, color=RED,  label="Anomaly", zorder=3)

    for bar in list(bars_n) + list(bars_a):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 12, f"{h:,}",
                ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_xticks(x);  ax.set_xticklabels(machines, fontsize=12)
    ax.set_ylabel("Sample count", fontsize=11)
    ax.set_title("Class Distribution — 10:1 Imbalance Requires SMOTE Correction",
                 fontsize=11, pad=12)
    ax.legend(fontsize=11);  ax.yaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    plt.tight_layout()
    _save(fig, "01_class_imbalance.png")


# ─── Chart 2: MFCC violin plots (fan) ────────────────────────────────────────

def chart2_mfcc_violin(X_te, y_te):
    # Derive top-5 MFCC features from the cross-machine SHAP CSV
    shap_df  = pd.read_csv("shap_crossmachine_comparison.csv")
    fan_feats = shap_df["Fan_Feature"].tolist()
    top5 = [f for f in fan_feats if f.startswith("mfcc")][:5]

    fig, axes = plt.subplots(1, 5, figsize=(17, 5), sharey=False)
    fig.suptitle(
        "Fan MFCC Distributions: Normal vs Anomaly  —  Top-5 SHAP Features",
        fontsize=12, y=1.02
    )
    norm_patch = mpatches.Patch(color=BLUE, alpha=0.8, label="Normal")
    anom_patch = mpatches.Patch(color=RED,  alpha=0.8, label="Anomaly")

    for i, feat in enumerate(top5):
        ax  = axes[i]
        idx = FEATURE_NAMES.index(feat)
        nv  = X_te[y_te == 0, idx]
        av  = X_te[y_te == 1, idx]

        parts = ax.violinplot([nv, av], positions=[0, 1],
                              showmedians=True, showmeans=False)
        for j, body in enumerate(parts["bodies"]):
            body.set_facecolor([BLUE, RED][j])
            body.set_edgecolor("black");  body.set_linewidth(0.6)
            body.set_alpha(0.78)
        for key in ("cmedians", "cbars", "cmins", "cmaxes"):
            parts[key].set_color("black");  parts[key].set_linewidth(1)

        ax.set_title(feat.replace("_", "\n"), fontsize=8.5)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Normal", "Anomaly"], fontsize=8)

    fig.legend(handles=[norm_patch, anom_patch], loc="upper right",
               fontsize=10, frameon=False)
    plt.tight_layout()
    _save(fig, "02_mfcc_violin_fan.png")


# ─── Chart 3: ROC curves ─────────────────────────────────────────────────────

def chart3_roc(machine, y_ev, probs):
    model_cfg = [
        ("lr",  "Logistic Regression", "#E15759"),
        ("rf",  "Random Forest",       "#76B7B2"),
        ("xgb", "XGBoost",             "#59A14F"),
    ]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random  (AUC = 0.500)")

    for key, label, color in model_cfg:
        fpr, tpr, _ = roc_curve(y_ev, probs[key])
        auc = roc_auc_score(y_ev, probs[key])
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{label}  (AUC = {auc:.4f})")

    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate",  fontsize=11)
    ax.set_title(f"ROC Curves — {machine.capitalize()}", fontsize=12)
    ax.legend(fontsize=9, loc="lower right")
    plt.tight_layout()
    _save(fig, f"03_roc_{machine}.png")


# ─── Chart 4: Confusion matrices ─────────────────────────────────────────────

def chart4_confusion(machine, y_ev, preds_xgb):
    cm = confusion_matrix(y_ev, preds_xgb, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    labels = np.array([["TN", "FP"], ["FN", "TP"]])

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = [0, 1]
    ax.set_xticks(ticks);  ax.set_yticks(ticks)
    ax.set_xticklabels(["Normal", "Anomaly"], fontsize=11)
    ax.set_yticklabels(["Normal", "Anomaly"], fontsize=11)
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("Actual",    fontsize=11)
    ax.set_title(
        f"XGBoost Confusion Matrix — {machine.capitalize()}\n"
        f"TP={tp}  TN={tn}  FP={fp}  FN={fn}",
        fontsize=10
    )

    thresh = cm.max() / 2
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i,j]}\n({labels[i,j]})",
                    ha="center", va="center", fontsize=12,
                    color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    _save(fig, f"04_confusion_{machine}.png")


# ─── Chart 5: Cross-machine grouped bar ──────────────────────────────────────

def chart5_crossmachine():
    df = pd.read_csv("results.csv")
    model_order = ["Logistic Regression", "Random Forest",
                   "XGBoost", "Isolation Forest (unsup.)"]
    short = {"Logistic Regression":       "LR",
             "Random Forest":             "RF",
             "XGBoost":                   "XGB",
             "Isolation Forest (unsup.)": "IF"}
    exp_colors = {"random_split": BLUE, "cross_machine": RED}
    exp_labels = {"random_split": "Random split (70/30)",
                  "cross_machine": "Cross-machine (id00+02→id04+06)"}

    for machine in ("fan", "pump"):
        sub = df[df["Machine"] == machine]
        x, w = np.arange(len(model_order)), 0.35

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.axhline(0.5, color="red", linestyle="--", lw=1.5,
                   label="Random baseline  (AUC = 0.50)", zorder=2)

        for offset, exp_key in zip([-w/2, w/2], ("random_split", "cross_machine")):
            exp_sub = sub[sub["Experiment"] == exp_key]
            aucs = [
                float(exp_sub[exp_sub["Model"] == m]["AUC-ROC"].iloc[0])
                if len(exp_sub[exp_sub["Model"] == m]) > 0 else np.nan
                for m in model_order
            ]
            bars = ax.bar(x + offset, aucs, w,
                          color=exp_colors[exp_key], label=exp_labels[exp_key],
                          zorder=3, alpha=0.85)
            for bar, val in zip(bars, aucs):
                if not np.isnan(val):
                    ax.text(bar.get_x() + bar.get_width() / 2,
                            val + 0.006, f"{val:.3f}",
                            ha="center", va="bottom", fontsize=7.5, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([short[m] for m in model_order], fontsize=12)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("AUC-ROC", fontsize=11)
        ax.set_title(f"Cross-Machine Generalisation — {machine.capitalize()}", fontsize=12)
        ax.legend(fontsize=9)
        ax.yaxis.grid(True, linestyle="--", alpha=0.35, zorder=0)
        ax.set_axisbelow(True)
        plt.tight_layout()
        _save(fig, f"05_crossmachine_{machine}.png")


# ─── Chart 6: SHAP beeswarm (fan cross-machine XGBoost) ──────────────────────

def chart6_shap_beeswarm(X_te, y_te, mid_te):
    xm, _, X_te_sc, _ = fit_crossmachine_xgb(X_te, y_te, mid_te)

    explainer = shap.TreeExplainer(xm)
    sv = explainer.shap_values(X_te_sc)
    if isinstance(sv, list):
        sv = sv[1]

    shap.summary_plot(sv, features=X_te_sc, feature_names=FEATURE_NAMES,
                      max_display=15, show=False)
    fig = plt.gcf()
    fig.set_size_inches(9, 7)
    plt.title("SHAP Beeswarm — XGBoost, Fan Cross-Machine Eval (id_04+06)",
              fontsize=11, pad=10)
    plt.tight_layout()
    out = os.path.join(CHARTS_DIR, "06_shap_beeswarm_fan.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"    Saved → {out}")


# ─── Chart 7: Mann-Whitney U + Cohen's d ─────────────────────────────────────

def chart7_mannwhitney(X_te, y_te):
    n_feat = X_te.shape[1]
    norm_X = X_te[y_te == 0]
    anom_X = X_te[y_te == 1]
    n_bonf = n_feat  # Bonferroni denominator

    rows = []
    for i in range(n_feat):
        nv, av = norm_X[:, i], anom_X[:, i]
        _, p_raw = stats.mannwhitneyu(av, nv, alternative="two-sided")
        p_bonf = min(p_raw * n_bonf, 1.0)
        pooled = np.sqrt((nv.var(ddof=1) + av.var(ddof=1)) / 2)
        d = (av.mean() - nv.mean()) / pooled if pooled > 1e-12 else 0.0
        rows.append({
            "Feature":    FEATURE_NAMES[i],
            "U_stat":     round(float(stats.mannwhitneyu(av, nv).statistic), 1),
            "p_raw":      float(p_raw),
            "p_bonf":     float(p_bonf),
            "cohens_d":   round(float(d), 4),
            "abs_d":      abs(float(d)),
            "significant": bool(p_bonf < 0.05),
        })

    df = pd.DataFrame(rows).sort_values("abs_d", ascending=False).reset_index(drop=True)
    df.to_csv("feature_pvalues.csv", index=False)

    top20 = df.head(20).sort_values("abs_d", ascending=True)
    colors = [GREEN if s else RED for s in top20["significant"]]

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(range(len(top20)), top20["abs_d"], color=colors, edgecolor="white", lw=0.4)
    ax.set_yticks(range(len(top20)))
    ax.set_yticklabels(top20["Feature"], fontsize=9)
    ax.set_xlabel("|Cohen's d| effect size", fontsize=11)
    ax.set_title(
        "Feature Significance — Mann-Whitney U  (Bonferroni corrected, n=102)\n"
        "Fan Test Set: Normal vs Anomaly",
        fontsize=11
    )
    sig_p   = mpatches.Patch(color=GREEN, label="p < 0.05 after Bonferroni")
    insig_p = mpatches.Patch(color=RED,   label="p ≥ 0.05  (not significant)")
    ax.legend(handles=[sig_p, insig_p], fontsize=9, loc="lower right")
    plt.tight_layout()
    _save(fig, "07_pvalues_features.png")
    return df


# ─── Chart 8: 5-fold stratified cross-validation ─────────────────────────────

def chart8_crossval(X_te, y_te):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    def make_pipe(model):
        return ImbPipeline([
            ("smote",  SMOTE(random_state=42)),
            ("scaler", StandardScaler()),
            ("model",  model),
        ])

    configs = {
        "Logistic Regression": make_pipe(
            LogisticRegression(class_weight="balanced", max_iter=1000,
                               random_state=42)
        ),
        "Random Forest": make_pipe(
            RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                   random_state=42, n_jobs=-1)
        ),
        "XGBoost": make_pipe(
            xgb.XGBClassifier(n_estimators=300, scale_pos_weight=1.0,
                               eval_metric="logloss", random_state=42,
                               n_jobs=-1, verbosity=0)
        ),
    }

    cv_rows = []
    for name, pipe in configs.items():
        print(f"    {name} …")
        scores = cross_val_score(pipe, X_te, y_te, cv=skf,
                                 scoring="roc_auc", n_jobs=1)
        print(f"      {np.round(scores, 4)}  →  "
              f"{scores.mean():.4f} ± {scores.std():.4f}")
        cv_rows.append({
            "Model":    name,
            "Mean AUC": round(float(scores.mean()), 4),
            "Std AUC":  round(float(scores.std()),  4),
        })

    df_cv = pd.DataFrame(cv_rows)
    df_cv.to_csv("crossval_results.csv", index=False)

    names  = df_cv["Model"].tolist()
    means  = df_cv["Mean AUC"].tolist()
    stds   = df_cv["Std AUC"].tolist()
    colors = [BLUE, GREEN, RED]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(names, means, yerr=stds, capsize=7,
                  color=colors, alpha=0.85, zorder=3,
                  error_kw={"elinewidth": 2, "capthick": 2, "ecolor": "black"})
    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2,
                m + s + 0.007, f"{m:.4f}\n±{s:.4f}",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("AUC-ROC", fontsize=11)
    ax.set_title(
        "5-Fold Stratified Cross-Validation — Fan Supervised Dataset\n"
        "(SMOTE applied within each fold; XGBoost scale_pos_weight=1 post-SMOTE)",
        fontsize=11
    )
    ax.yaxis.grid(True, linestyle="--", alpha=0.35, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=10)
    plt.tight_layout()
    _save(fig, "08_crossval_results.png")
    return df_cv


# ─── Utility ──────────────────────────────────────────────────────────────────

def _save(fig, fname):
    out = os.path.join(CHARTS_DIR, fname)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved → {out}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 62)
    print("  DCASE Report Charts Generator")
    print("=" * 62)

    # ── Load / cache features ─────────────────────────────────────
    print("\n── Features ────────────────────────────────────────────────")
    X_tr_fan,  y_tr_fan,  mid_tr_fan,  X_te_fan,  y_te_fan,  mid_te_fan  = load_or_extract("fan")
    X_tr_pump, y_tr_pump, mid_tr_pump, X_te_pump, y_te_pump, mid_te_pump = load_or_extract("pump")
    print(f"    Fan  train {X_tr_fan.shape} | test {X_te_fan.shape}")
    print(f"    Pump train {X_tr_pump.shape} | test {X_te_pump.shape}")

    # ── Fit supervised models (reused by charts 3 & 4) ───────────
    print("\n── Fitting random-split models (charts 3 & 4) ──────────────")
    print("  Fan …")
    fan_models, _, _, fan_Xev, fan_yev, fan_probs, fan_preds = fit_random_split(X_te_fan, y_te_fan)
    print("  Pump …")
    pump_models, _, _, pump_Xev, pump_yev, pump_probs, pump_preds = fit_random_split(X_te_pump, y_te_pump)

    # ── Charts ────────────────────────────────────────────────────
    print("\n── Chart 1: Class imbalance ────────────────────────────────")
    chart1_class_imbalance(y_te_fan, y_te_pump)

    print("\n── Chart 2: MFCC violin plots (fan) ────────────────────────")
    chart2_mfcc_violin(X_te_fan, y_te_fan)

    print("\n── Chart 3: ROC curves ─────────────────────────────────────")
    chart3_roc("fan",  fan_yev,  fan_probs)
    chart3_roc("pump", pump_yev, pump_probs)

    print("\n── Chart 4: Confusion matrices ─────────────────────────────")
    chart4_confusion("fan",  fan_yev,  fan_preds["xgb"])
    chart4_confusion("pump", pump_yev, pump_preds["xgb"])

    print("\n── Chart 5: Cross-machine bar charts ───────────────────────")
    chart5_crossmachine()

    print("\n── Chart 6: SHAP beeswarm (fan cross-machine) ──────────────")
    chart6_shap_beeswarm(X_te_fan, y_te_fan, mid_te_fan)

    print("\n── Chart 7: Mann-Whitney U + Cohen's d (fan) ───────────────")
    df_mw = chart7_mannwhitney(X_te_fan, y_te_fan)

    print("\n── Chart 8: 5-fold cross-validation (fan) ──────────────────")
    df_cv = chart8_crossval(X_te_fan, y_te_fan)

    # ── Summary ───────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print("  Key Numbers")
    print("=" * 62)

    print("\n  AUC-ROC — random split (30% eval):")
    df_res = pd.read_csv("results.csv")
    for machine in ("fan", "pump"):
        sub = df_res[(df_res["Machine"] == machine) & (df_res["Experiment"] == "random_split")]
        for _, r in sub.iterrows():
            print(f"    {machine:<4}  {r['Model']:<30} AUC={r['AUC-ROC']:.4f}")

    print("\n  5-Fold CV — Fan (AUC mean ± std):")
    for _, r in df_cv.iterrows():
        print(f"    {r['Model']:<30} {r['Mean AUC']:.4f} ± {r['Std AUC']:.4f}")

    print("\n  Top 10 features by |Cohen's d| (Fan, Bonferroni n=102):")
    for _, r in df_mw.head(10).iterrows():
        sig = "sig" if r["significant"] else "ns "
        print(f"    {r['Feature']:<22} d={r['cohens_d']:+.3f}  "
              f"p_bonf={r['p_bonf']:.2e}  [{sig}]")

    n_sig = df_mw["significant"].sum()
    print(f"\n  {n_sig}/102 features significant after Bonferroni correction.")

    print("\n  Output files:")
    for f in sorted(os.listdir(CHARTS_DIR)):
        print(f"    report_charts/{f}")
    for f in ("feature_pvalues.csv", "crossval_results.csv"):
        print(f"    {f}")
    print("\n  Done.\n")


if __name__ == "__main__":
    main()
