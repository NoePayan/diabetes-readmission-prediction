# AI_AUDIT case 2 evidence: 5-fold CV with a random split by encounter vs the patient-grouped folds of Week 2.
# Usage (from the repo root): python ai-governance/evidence/split_audit.py . ai-governance/evidence/split_audit_results.csv
# Same preprocessing and hyperparameters as Weeks 3-4; training rows only (the test set is not used).
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(sys.argv[1]); W2, W3 = ROOT/"Week_2"/"outputs", ROOT/"Week_3"/"outputs"
cfg = json.loads((W2/"feature_config.json").read_text(encoding="utf-8"))
NUM, CAT = cfg["numeric"], cfg["categorical"]; FEAT = NUM + CAT
data = pd.read_csv(W2/"diabetic_clean.csv.gz", dtype={c: "object" for c in CAT})
tr = data[data["split"] == "train"].reset_index(drop=True)
X, y, g, folds = tr[FEAT], tr["target"].to_numpy(), tr["patient_nbr"].to_numpy(), tr["fold"].to_numpy()
bp = json.loads((W3/"best_params.json").read_text(encoding="utf-8"))
gbp = bp.get("Gradient boosting") or next(v for k, v in bp.items() if "oost" in k)
print("GB params", gbp)

def prep():
    return ColumnTransformer([
        ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), NUM),
        ("cat", Pipeline([("i", SimpleImputer(strategy="constant", fill_value="Unknown")),
                          ("o", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50, sparse_output=False))]), CAT)])
models = {
    "Gradient boosting (final)": lambda: Pipeline([("p", prep()), ("c", HistGradientBoostingClassifier(**gbp, early_stopping=False, random_state=42))]),
    "Random forest": lambda: Pipeline([("p", prep()), ("c", RandomForestClassifier(n_estimators=300, **bp["Random forest"], n_jobs=-1, random_state=42))]),
    "Logistic regression (baseline)": lambda: Pipeline([("p", prep()), ("c", LogisticRegression(class_weight="balanced", max_iter=3000, random_state=42))]),
}
rand_folds = np.empty(len(y), int)
for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)):
    rand_folds[va] = k
splits = {"random (by encounter)": rand_folds, "grouped (by patient)": folds}
# leakage size
for name, f in splits.items():
    seen = np.mean([np.isin(g[f == k], g[f != k]).mean() for k in np.unique(f)])
    pat_multi = pd.Series(f).groupby(g).nunique().gt(1).sum()
    print(f"{name}: share of validation encounters whose patient is also in training = {seen:.3%}; patients spread over >1 fold = {pat_multi}")
rows = []
for m, mk in models.items():
    for s, f in splits.items():
        pr, roc = [], []
        for k in np.unique(f):
            t0 = time.time(); a, b = f != k, f == k
            p = mk().fit(X[a], y[a]).predict_proba(X[b])[:, 1]
            pr.append(average_precision_score(y[b], p)); roc.append(roc_auc_score(y[b], p))
        rows.append({"model": m, "split": s, "PR-AUC": np.mean(pr), "PR-AUC sd": np.std(pr, ddof=1), "ROC-AUC": np.mean(roc)})
        print(rows[-1], flush=True)
res = pd.DataFrame(rows); print(res.round(4).to_string())
res.to_csv(sys.argv[2], index=False)
