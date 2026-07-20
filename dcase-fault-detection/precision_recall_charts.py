"""
precision_recall_charts.py
--------------------------
Computes per-class and macro precision & recall for all models
(Logistic Regression, Random Forest, XGBoost, Isolation Forest)
across both experiments (random split, cross-machine) for fan and pump.

Outputs
-------
  report_charts/09_precision_recall_fan.png
  report_charts/10_precision_recall_pump.png
  report_charts/11_precision_recall_heatmap.png
  report_charts/12_precision_recall_combined.png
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

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score
from imblearn.over_sampling import SMOTE
import xgboost as xgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import CM_TRAIN_IDS, CM_TEST_IDS

CACHE_DIR  = "features_cache"
CHARTS_DIR = "report_charts"
os.makedirs(CHARTS_DIR, exist_ok=True)

BLUE   = "#4878CF"
RED    = "#D65F5F"
GREEN  = "#59A14F"
ORANGE = "#E07B39"

MODEL_NAMES = ["Logistic Regression", "Random Forest", "XGBoost", "Isolation Forest"]
SHORT_NAMES = ["LR", "RF", "XGB", "IF"]

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10})


# ─── Load cached features ────────────────────────────────────────────────────

def load_cache(machine):
    def _load(split, key):
        p = os.path.join(CACHE_DIR, f"{machine}_{split}_{key}.npy")
        return np.load(p, allow_pickle=True)

    X_tr  = _load("train", "X");   y_tr  = _load("train", "y")
    mid_tr = _load("train", "mid")
    X_te  = _load("test",  "X");   y_te  = _load("test",  "y")
    mid_te = _load("test",  "mid")
    return X_tr, y_tr, mid_tr, X_te, y_te, mid_te


# ─── Model fitting ───────────────────────────────────────────────────────────

def fit_and_predict(X_tr, y_tr, X_te):
    """SMOTE → scale → fit LR / RF / XGB. Returns preds dict."""
    X_res, y_res = SMOTE(random_state=42).fit_resample(X_tr, y_tr)
    sc = StandardScaler()
    Xr = sc.fit_transform(X_res)
    Xt = sc.transform(X_te)

    lr = LogisticRegression(class_weight="balanced", max_iter=1000,
                            random_state=42, n_jobs=-1)
    lr.fit(Xr, y_res)

    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                random_state=42, n_jobs=-1)
    rf.fit(Xr, y_res)

    sp = (y_res == 0).sum() / max((y_res == 1).sum(), 1)
    xm = xgb.XGBClassifier(n_estimators=300, scale_pos_weight=sp,
                            eval_metric="logloss", random_state=42,
                            n_jobs=-1, verbosity=0)
    xm.fit(Xr, y_res)

    return {
        "Logistic Regression": lr.predict(Xt),
        "Random Forest":       rf.predict(Xt),
        "XGBoost":             xm.predict(Xt),
    }


def fit_isoforest(X_normals, X_te):
    sc = StandardScaler()
    Xn = sc.fit_transform(X_normals)
    Xt = sc.transform(X_te)
    iso = IsolationForest(n_estimators=300, contamination="auto",
                          random_state=42, n_jobs=-1)
    iso.fit(Xn)
    return (iso.predict(Xt) == -1).astype(int)


# ─── Metric computation ──────────────────────────────────────────────────────

def compute_metrics(y_true, preds_dict):
    rows = []
    for model, y_pred in preds_dict.items():
        rows.append({
            "Model":            model,
            "Precision_Anomaly": round(precision_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
            "Recall_Anomaly":    round(recall_score(   y_true, y_pred, pos_label=1, zero_division=0), 4),
            "Precision_Normal":  round(precision_score(y_true, y_pred, pos_label=0, zero_division=0), 4),
            "Recall_Normal":     round(recall_score(   y_true, y_pred, pos_label=0, zero_division=0), 4),
            "Precision_Macro":   round(precision_score(y_true, y_pred, average="macro", zero_division=0), 4),
            "Recall_Macro":      round(recall_score(   y_true, y_pred, average="macro", zero_division=0), 4),
        })
    return pd.DataFrame(rows)


def run_experiments(machine):
    print(f"  [{machine.upper()}] Loading cache …")
    X_tr, y_tr, mid_tr, X_te, y_te, mid_te = load_cache(machine)

    # ── Experiment 1: Random 70/30 split ─────────────────────────
    print(f"  [{machine.upper()}] Random split …")
    X_sup_tr, X_eval, y_sup_tr, y_eval = train_test_split(
        X_te, y_te, test_size=0.30, random_state=42, stratify=y_te
    )
    rs_preds = fit_and_predict(X_sup_tr, y_sup_tr, X_eval)
    rs_preds["Isolation Forest"] = fit_isoforest(X_tr[y_tr == 0], X_eval)
    rs_df = compute_metrics(y_eval, rs_preds)
    rs_df.insert(0, "Experiment", "random_split")

    # ── Experiment 2: Cross-machine ───────────────────────────────
    print(f"  [{machine.upper()}] Cross-machine …")
    tr_mask = np.isin(mid_te, list(CM_TRAIN_IDS))
    te_mask = np.isin(mid_te, list(CM_TEST_IDS))
    X_cm_tr, y_cm_tr = X_te[tr_mask], y_te[tr_mask]
    X_cm_te, y_cm_te = X_te[te_mask], y_te[te_mask]

    cm_preds = fit_and_predict(X_cm_tr, y_cm_tr, X_cm_te)
    if_cm_normals = X_tr[np.isin(mid_tr, list(CM_TRAIN_IDS))]
    cm_preds["Isolation Forest"] = fit_isoforest(if_cm_normals, X_cm_te)
    cm_df = compute_metrics(y_cm_te, cm_preds)
    cm_df.insert(0, "Experiment", "cross_machine")

    result = pd.concat([rs_df, cm_df], ignore_index=True)
    result.insert(0, "Machine", machine)
    return result


# ─── Charts ──────────────────────────────────────────────────────────────────

def _save(fig, fname):
    out = os.path.join(CHARTS_DIR, fname)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved → {out}")


def chart_per_machine(df, machine, fname):
    """
    2-row (experiment) × grouped bars showing Precision & Recall (anomaly class)
    for all 4 models.
    """
    exp_labels = {
        "random_split":  "Experiment 1 — Random Split (70/30)",
        "cross_machine": "Experiment 2 — Cross-Machine (id00+02 → id04+06)",
    }
    x = np.arange(len(MODEL_NAMES))
    w = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    fig.suptitle(f"Precision & Recall (Anomaly Class) — {machine.capitalize()}",
                 fontsize=13, y=1.02)

    for ax, exp_key in zip(axes, ["random_split", "cross_machine"]):
        sub = df[(df["Machine"] == machine) & (df["Experiment"] == exp_key)]
        sub = sub.set_index("Model").reindex(MODEL_NAMES)

        prec = sub["Precision_Anomaly"].values.astype(float)
        rec  = sub["Recall_Anomaly"].values.astype(float)

        b1 = ax.bar(x - w/2, prec, w, color=BLUE,  label="Precision", zorder=3, alpha=0.88)
        b2 = ax.bar(x + w/2, rec,  w, color=RED,   label="Recall",    zorder=3, alpha=0.88)

        for bar, val in zip(list(b1) + list(b2), list(prec) + list(rec)):
            if not np.isnan(val):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        val + 0.013, f"{val:.3f}",
                        ha="center", va="bottom", fontsize=7.5, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(SHORT_NAMES, fontsize=11)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Score", fontsize=11)
        ax.set_title(exp_labels[exp_key], fontsize=10)
        ax.yaxis.grid(True, linestyle="--", alpha=0.35, zorder=0)
        ax.set_axisbelow(True)
        ax.legend(fontsize=10)

    plt.tight_layout()
    _save(fig, fname)


def chart_heatmap(df):
    """
    Heatmap: rows = Machine × Model, cols = Metric × Experiment.
    Shows Precision_Anomaly and Recall_Anomaly.
    """
    metrics = ["Precision_Anomaly", "Recall_Anomaly",
               "Precision_Normal",  "Recall_Normal",
               "Precision_Macro",   "Recall_Macro"]
    col_labels = ["Prec\nAnom", "Rec\nAnom",
                  "Prec\nNorm", "Rec\nNorm",
                  "Prec\nMacro","Rec\nMacro"]

    exp_keys = ["random_split", "cross_machine"]
    exp_short = {"random_split": "RS", "cross_machine": "CM"}

    all_cols = []
    col_ticks = []
    for exp in exp_keys:
        for i, m in enumerate(metrics):
            all_cols.append((exp, m))
            col_ticks.append(f"{exp_short[exp]}\n{col_labels[i]}")

    rows_index = []
    data = []
    for machine in ["fan", "pump"]:
        for model in MODEL_NAMES:
            rows_index.append(f"{machine.capitalize()}\n{model[:3]+'…' if len(model)>14 else model}")
            row_vals = []
            for exp, metric in all_cols:
                sub = df[(df["Machine"] == machine) &
                         (df["Experiment"] == exp) &
                         (df["Model"] == model)]
                row_vals.append(float(sub[metric].iloc[0]) if len(sub) else np.nan)
            data.append(row_vals)

    mat = np.array(data, dtype=float)

    fig, ax = plt.subplots(figsize=(14, 7))
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    plt.colorbar(im, ax=ax, label="Score", fraction=0.02, pad=0.02)

    ax.set_xticks(range(len(all_cols)))
    ax.set_xticklabels(col_ticks, fontsize=8)
    ax.set_yticks(range(len(rows_index)))
    ax.set_yticklabels(rows_index, fontsize=9)

    # Add vertical separators between experiments
    ax.axvline(len(metrics) - 0.5, color="black", lw=2)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=7.5,
                        color="black" if 0.35 < v < 0.85 else "white")

    ax.set_title(
        "Precision & Recall Heatmap — All Models, Both Machines, Both Experiments\n"
        "(RS = Random Split  |  CM = Cross-Machine)",
        fontsize=11, pad=10
    )
    plt.tight_layout()
    _save(fig, "11_precision_recall_heatmap.png")


def chart_combined_summary(df):
    """
    Side-by-side grouped bar: Anomaly Precision + Recall for all 4 models,
    grouped by machine × experiment (4 groups of 4 bars each).
    Two metrics side by side within each group.
    """
    groups = [
        ("fan",  "random_split",  "Fan RS"),
        ("fan",  "cross_machine", "Fan CM"),
        ("pump", "random_split",  "Pump RS"),
        ("pump", "cross_machine", "Pump CM"),
    ]

    model_colors = [BLUE, GREEN, RED, ORANGE]
    n_groups = len(groups)
    n_models = len(MODEL_NAMES)
    total_width = 0.8
    bar_w = total_width / n_models

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    metric_labels = ["Precision (Anomaly Class)", "Recall (Anomaly Class)"]
    metric_keys   = ["Precision_Anomaly",          "Recall_Anomaly"]

    for ax, metric_key, metric_label in zip(axes, metric_keys, metric_labels):
        x = np.arange(n_groups)

        for mi, (model, color) in enumerate(zip(MODEL_NAMES, model_colors)):
            vals = []
            for machine, exp, _ in groups:
                sub = df[(df["Machine"] == machine) &
                         (df["Experiment"] == exp) &
                         (df["Model"] == model)]
                vals.append(float(sub[metric_key].iloc[0]) if len(sub) else np.nan)

            offset = (mi - n_models / 2 + 0.5) * bar_w
            bars = ax.bar(x + offset, vals, bar_w,
                          color=color, label=SHORT_NAMES[mi],
                          zorder=3, alpha=0.88, edgecolor="white", lw=0.5)
            for bar, val in zip(bars, vals):
                if not np.isnan(val):
                    ax.text(bar.get_x() + bar.get_width() / 2,
                            val + 0.012, f"{val:.2f}",
                            ha="center", va="bottom", fontsize=6.5, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([g[2] for g in groups], fontsize=11)
        ax.set_ylim(0, 1.18)
        ax.set_ylabel("Score", fontsize=11)
        ax.set_title(metric_label, fontsize=12)
        ax.yaxis.grid(True, linestyle="--", alpha=0.35, zorder=0)
        ax.set_axisbelow(True)
        ax.legend(title="Model", fontsize=9, title_fontsize=9,
                  loc="upper right", framealpha=0.8)

        # Shade alternating groups
        for i in range(n_groups):
            if i % 2 == 1:
                ax.axvspan(i - 0.5, i + 0.5, color="grey", alpha=0.06, zorder=0)

    fig.suptitle(
        "Anomaly Detection: Precision & Recall Across All Models, Machines, and Experiments\n"
        "(RS = Random Split 70/30  |  CM = Cross-Machine id_00+02 → id_04+06)",
        fontsize=12, y=1.02
    )
    plt.tight_layout()
    _save(fig, "12_precision_recall_combined.png")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 62)
    print("  Precision & Recall Charts")
    print("=" * 62)

    frames = []
    for machine in ["fan", "pump"]:
        frames.append(run_experiments(machine))

    df = pd.concat(frames, ignore_index=True)

    # Print summary table
    print("\n" + "=" * 70)
    print("  PRECISION & RECALL SUMMARY (Anomaly Class)")
    print("=" * 70)
    fmt = f"{'Machine':<6} {'Experiment':<14} {'Model':<28} {'Prec':>6} {'Recall':>6}"
    print(fmt)
    print("─" * 70)
    for _, r in df.iterrows():
        exp_s = "rand" if r["Experiment"] == "random_split" else "x-mach"
        print(f"{r['Machine']:<6} {exp_s:<14} {r['Model']:<28} "
              f"{r['Precision_Anomaly']:>6.4f} {r['Recall_Anomaly']:>6.4f}")
    print("─" * 70)

    print("\n── Charts ─────────────────────────────────────────────────")
    chart_per_machine(df, "fan",  "09_precision_recall_fan.png")
    chart_per_machine(df, "pump", "10_precision_recall_pump.png")
    chart_heatmap(df)
    chart_combined_summary(df)

    print("\n  Done.\n")


if __name__ == "__main__":
    main()
