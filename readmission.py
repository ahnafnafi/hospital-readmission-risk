"""Which diabetic patients will be back in hospital within 30 days?

Run:  python readmission.py      (about 2 minutes)
"""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
       "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses", "age_mid"]
CAT = ["admission_type_id", "discharge_disposition_id", "admission_source_id", "medical_specialty",
       "diag_group", "A1Cresult", "max_glu_serum", "insulin", "change", "diabetesMed"]
# Race and gender are NOT used to predict. They are kept only to check fairness.


def icd_group(c):
    """Turn the main diagnosis code (ICD-9) into a broad group."""
    if c == "?" : return "Missing"
    if c[0] in "VE": return "Other"
    n = float(c)
    if int(n) == 250: return "Diabetes"
    for lo, hi, g in [(390, 459, "Circulatory"), (460, 519, "Respiratory"), (520, 579, "Digestive"),
                      (580, 629, "Genitourinary"), (710, 739, "Musculoskeletal"), (800, 999, "Injury"), (140, 239, "Cancer")]:
        if lo <= int(n) <= hi or (g == "Circulatory" and int(n) == 785) or (g == "Respiratory" and int(n) == 786): return g
    return "Other"


def load():
    d = pd.read_csv("data/diabetic_data.csv.gz", low_memory=False, keep_default_na=False)
    n0 = len(d)
    # Patients who died or went to hospice cannot be readmitted, so they do not belong on a call list.
    d = d[~d.discharge_disposition_id.isin([11, 13, 14, 19, 20, 21])].copy()
    d["y"] = (d.readmitted == "<30").astype(int)
    d["age_mid"] = d.age.str.extract(r"\[(\d+)-")[0].astype(int) + 5
    d["diag_group"] = d.diag_1.map(icd_group)
    top = d.medical_specialty.value_counts().index[:12]
    d["medical_specialty"] = d.medical_specialty.where(d.medical_specialty.isin(top), "Other").replace("?", "Missing")
    d[CAT] = d[CAT].astype(str)
    return d.reset_index(drop=True), n0


def models():
    lr = make_pipeline(ColumnTransformer([("n", StandardScaler(), NUM), ("c", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CAT)]),
                       LogisticRegression(max_iter=2000, C=0.1))
    gb = make_pipeline(ColumnTransformer([("n", "passthrough", NUM), ("c", OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=False), CAT)]),
                       HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_leaf_nodes=15, random_state=0))
    return {"Logistic regression": lr, "Gradient boosting": gb}


def main():
    d, n0 = load()
    R = {"stays_raw": n0, "stays_used": len(d), "patients": int(d.patient_nbr.nunique()), "base_rate": d.y.mean()}
    tr, te = next(GroupShuffleSplit(1, test_size=0.25, random_state=0).split(d, groups=d.patient_nbr))
    tr, te = d.iloc[tr], d.iloc[te].copy()
    R["test_stays"] = len(te); R["patients_in_both"] = len(set(tr.patient_nbr) & set(te.patient_nbr))

    # Simple rule first: rank by how many hospital stays the patient had last year.
    scores = {"Rule: inpatient stays last year": te.number_inpatient.values.astype(float)}
    for n, m in models().items(): scores[n] = m.fit(tr[NUM + CAT], tr.y).predict_proba(te[NUM + CAT])[:, 1]
    k = int(0.10 * len(te)); rng = np.random.default_rng(0); tie = rng.random(len(te))
    def top(s): return np.lexsort((tie, -s))[:k]
    R["models"] = {n: {"auc": roc_auc_score(te.y, s), "avg_precision": average_precision_score(te.y, s),
                       "caught_in_top10pct": te.y.values[top(s)].sum() / te.y.sum(), "hit_rate_top10pct": te.y.values[top(s)].mean()} for n, s in scores.items()}
    # Is the model better than the rule? Resample patients.
    pid = te.patient_nbr.values; u, inv = np.unique(pid, return_inverse=True); order = np.argsort(inv); starts = np.searchsorted(inv[order], np.arange(len(u) + 1))
    gb, lr, rule, y = scores["Gradient boosting"], scores["Logistic regression"], scores["Rule: inpatient stays last year"], te.y.values
    dif = []
    for _ in range(300):
        c = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv]; i = np.repeat(np.arange(len(y)), c)
        dif.append((roc_auc_score(y[i], gb[i]) - roc_auc_score(y[i], rule[i]), roc_auc_score(y[i], gb[i]) - roc_auc_score(y[i], lr[i])))
    q = np.percentile(dif, [2.5, 97.5], axis=0); R["auc_gain_vs_rule_ci95"] = q[:, 0].tolist(); R["auc_gain_vs_logistic_ci95"] = q[:, 1].tolist()

    # Honest probabilities? Compare plain and "balanced" training, a common shortcut.
    bal = models()["Logistic regression"]; bal.set_params(logisticregression__class_weight="balanced"); pb = bal.fit(tr[NUM + CAT], tr.y).predict_proba(te[NUM + CAT])[:, 1]
    R["calibration"] = {n: {"mean_predicted": p.mean(), "actual": y.mean(), "brier": brier_score_loss(y, p), "auc": roc_auc_score(y, p)} for n, p in {"Gradient boosting": gb, "Logistic regression": lr, "Logistic, class-balanced": pb}.items()}

    # Fairness: with one shared cut-off, who gets missed?
    te["flag"] = 0; te.iloc[top(gb), te.columns.get_loc("flag")] = 1; te["p"] = gb
    te["age_band"] = pd.cut(te.age_mid, [0, 50, 70, 100], labels=["under 50", "50-69", "70+"])
    R["groups"] = {f"{c}: {g}": {"stays": len(x), "readmitted": x.y.mean(), "predicted": x.p.mean(), "flagged": x.flag.mean(), "caught": x.flag[x.y == 1].mean(), "auc": roc_auc_score(x.y, x.p)}
                   for c in ("race", "gender", "age_band") for g, x in te.groupby(c, observed=True) if x.y.sum() >= 50}

    # What would a careless split (same patient on both sides) have claimed?
    a, b = train_test_split(d, test_size=0.25, random_state=0, stratify=d.y)
    R["careless_split_auc"] = roc_auc_score(b.y, models()["Gradient boosting"].fit(a[NUM + CAT], a.y).predict_proba(b[NUM + CAT])[:, 1])
    json.dump(R, open("results.json", "w"), indent=2, default=float); print(json.dumps(R, indent=1, default=float))

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
    fig, ax = plt.subplots(figsize=(6, 4.6))
    for n, p, c in (("Gradient boosting", gb, "#2563a8"), ("Logistic, class-balanced", pb, "#c2410c")):
        t, x = calibration_curve(y, p, n_bins=10, strategy="quantile"); ax.plot(x * 100, t * 100, "o-", color=c, label=n)
    ax.plot([0, 80], [0, 80], "--", color="#9aa3ad", label="Perfectly honest"); ax.legend(frameon=False)
    ax.set(xlabel="Risk the model stated (%)", ylabel="Patients actually readmitted (%)", title="A common shortcut makes risks look far too high"); fig.tight_layout(); fig.savefig("figures/calibration.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.5, 4)); x = np.arange(1, 101)
    for n, c in zip(scores, ("#9aa3ad", "#0f766e", "#2563a8")):
        o = np.lexsort((tie, -scores[n])); cum = np.cumsum(y[o]) / y.sum() * 100; ax.plot(x, [cum[int(len(y) * i / 100) - 1] for i in x], color=c, label=n)
    ax.plot([0, 100], [0, 100], "--", color="#d4d4d8", label="Random"); ax.legend(frameon=False)
    ax.set(xlabel="Share of patients called (%)", ylabel="Readmissions reached (%)", title="Who to call first"); fig.tight_layout(); fig.savefig("figures/reach.png"); plt.close(fig)


if __name__ == "__main__":
    main()
