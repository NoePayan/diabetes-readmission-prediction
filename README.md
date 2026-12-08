# Predicting Early Hospital Readmission of Diabetic Patients

Machine learning project, ESILV A4 (2026–2027). We predict whether a hospital encounter of a diabetic patient will be followed by a **readmission within 30 days**, using only the information available at discharge.

**Team:** Thierno Diallo · Noe Payan · Joe Vaseekaran · Lisandru Zuccarelli

## Contents

- [Problem](#problem)
- [Dataset](#dataset)
- [Method](#method)
- [Results](#results)
- [AI governance](#ai-governance)
- [Getting started](#getting-started)
- [Repository structure](#repository-structure)
- [Roadmap](#roadmap)
- [Limitations](#limitations)
- [References](#references)

## Problem

Early readmissions are costly and can signal that a patient needed closer follow-up. A hospital cannot contact every patient after discharge, so a risk score could help the follow-up team decide whom to review first.

**Main question:** can a model identify the encounters followed by a readmission within 30 days, and do better than a simple logistic regression?

**Second question:** which variables are the most useful, and does a smaller feature set give similar results?

| | |
| --- | --- |
| Task | Supervised binary classification |
| Positive class (`y = 1`) | `readmitted == "<30"` (11.4 % of training encounters) |
| Negative class (`y = 0`) | `readmitted` is `">30"` or `"NO"` |
| Prediction point | Hospital discharge |
| Main metric | PR-AUC (average precision) |

## Dataset

[Diabetes 130-US Hospitals for Years 1999–2008](https://doi.org/10.24432/C5230J) (UCI Machine Learning Repository): 101,766 encounters of 71,518 patients, 50 columns covering demographics, admission details, previous visits, diagnoses, lab results and diabetes medications.

The data is included in the repository, so there is nothing to download:

| File | Content |
| --- | --- |
| [diabetic_data.csv](diabetic_data.csv) | Raw encounters |
| [IDS_mapping.csv](IDS_mapping.csv) | Meaning of the admission and discharge codes |
| [diabetic_clean.csv.gz](Week_2/outputs/diabetic_clean.csv.gz) | Clean dataset, with the fixed `split` and `fold` assignment |
| [feature_config.json](Week_2/outputs/feature_config.json) | Feature lists, dropped columns and split parameters |

## Method

1. **Cohort.** Encounters ending in death or hospice are removed, because readmission cannot be observed normally for them. This leaves 99,343 encounters of 69,990 patients.
2. **Row-wise cleaning.** `?` becomes missing, age intervals become midpoints, ICD-9 codes are grouped into 9 clinical categories (plus `Missing`), and tests that were not taken become `NotMeasured`.
3. **Split by patient.** 20 % of the patients are held out as a test set (`GroupShuffleSplit`). The others form 5 cross-validation folds (`StratifiedGroupKFold`). The seed is fixed to 42.
4. **Features.** 43 features are kept (9 numerical, 34 categorical). `weight` (97 % missing) and three medications that are constant in the training data are dropped.
5. **Preprocessing pipeline.** Median imputation and standardisation for numerical features; an `Unknown` level and one-hot encoding for categorical features, with rare levels merged.
6. **Baselines.** A majority-class classifier and a logistic regression with `class_weight="balanced"`.
7. **Models (week 3).** Tuned logistic regressions (L2, L1), random forest, histogram gradient boosting, and a soft-voting ensemble (L1, forest and boosting). All use the same folds and preprocessing.
8. **Tuning (week 3).** Nested cross-validation: the fold used to report a score never takes part in choosing its hyperparameters. Forest configurations are compared with 100 trees, and the selected ones are trained with 300.
9. **Feature selection (week 3).** Filter (mutual information), wrapper (forward selection) and embedded (L1), repeated inside each outer training set.
10. **Final decisions (week 4).** Class weighting, feature set and flagging threshold are chosen on the training folds only, with rules fixed in advance, then the protocol is frozen in `final_protocol.json`.
11. **Single test evaluation (week 4).** The final model is refitted on all training patients and evaluated **once** on the held-out patients, with patient-level bootstrap confidence intervals, paired comparisons with the baseline, calibration, fairness by sex, race and age, and permutation importance.

### Preventing data leakage

| Risk | Safeguard |
| --- | --- |
| Same patient in training and evaluation data | Every split is grouped by `patient_nbr` and checked with assertions |
| Statistics learned from evaluation data | Imputation, scaling and encoding are refitted inside each training fold |
| Test set influencing decisions | All decisions use training patients only; the protocol is frozen before the test set is read, and the test set is used once (week 4) |
| Identifiers or target used as features | `encounter_id`, `patient_nbr` and `readmitted` are excluded |
| Tuning or feature selection on the evaluated fold | Nested cross-validation; selection is repeated without the outer fold |
| Early stopping on a random internal split, which separates the encounters of one patient | `early_stopping=False`; the number of trees is tuned instead |
| Undetected leak | With shuffled labels, the week-3 gradient boosting falls back to chance (PR-AUC 0.115, ROC-AUC 0.499), and so does the week-2 baseline (PR-AUC 0.115, ROC-AUC 0.496) |

## Results

Weeks 2 and 3: 5-fold cross-validation on the training patients (79,541 encounters), mean ± standard deviation over folds. Week 4: single evaluation on the held-out test patients.

### Week 2: baselines

| Metric | Majority class | Logistic regression |
| --- | --- | --- |
| **PR-AUC** (main metric) | 0.114 ± 0.000 | **0.214 ± 0.002** |
| ROC-AUC | 0.500 ± 0.000 | **0.663 ± 0.007** |
| Precision, top 20 % flagged | 0.117 ± 0.006 | **0.215 ± 0.004** |
| Recall, top 20 % flagged | 0.204 ± 0.010 | **0.376 ± 0.007** |
| Balanced accuracy (threshold 0.5) | 0.500 ± 0.000 | **0.616 ± 0.008** |
| Recall (threshold 0.5) | 0.000 ± 0.000 | **0.548 ± 0.015** |
| Accuracy (threshold 0.5) | **0.886 ± 0.000** | 0.668 ± 0.004 |

- **Accuracy is misleading.** The majority class has the best accuracy but never finds an early readmission.
- **The logistic regression almost doubles the PR-AUC.** Flagging the 20 % highest-risk encounters catches about 38 % of early readmissions, and about 1 flagged encounter in 5 is a true one (about 1 in 9 at random).
- **No sign of over-fitting.** Training PR-AUC is 0.221 against 0.214 in validation, which motivates more flexible models in week 3.
- **Previous inpatient visits** have the largest coefficient among the numerical features. This is an association, not a cause.

All metrics are in [baseline_cv_results.csv](Week_2/outputs/baseline_cv_results.csv).

### Week 3: models

| Model | PR-AUC | ROC-AUC | Precision, top 20 % | Recall, top 20 % | PR-AUC gain vs baseline | p (Holm) |
| --- | --- | --- | --- | --- | --- | --- |
| **Gradient boosting** | **0.230 ± 0.004** | 0.674 ± 0.008 | **0.227 ± 0.006** | **0.396 ± 0.010** | **+7.0 %** | 0.010 |
| Soft-voting ensemble | 0.228 ± 0.003 | **0.676 ± 0.008** | 0.224 ± 0.006 | 0.392 ± 0.011 | +6.4 % | 0.007 |
| Random forest | 0.227 ± 0.005 | 0.673 ± 0.008 | 0.223 ± 0.007 | 0.389 ± 0.012 | +5.7 % | 0.055 |
| L1 logistic regression (tuned) | 0.215 ± 0.002 | 0.664 ± 0.007 | 0.215 ± 0.004 | 0.376 ± 0.008 | +0.1 % | 1.000 |
| L2 logistic regression (tuned) | 0.214 ± 0.002 | 0.664 ± 0.007 | 0.215 ± 0.006 | 0.376 ± 0.010 | 0.0 % | 1.000 |
| Logistic regression (week-2 baseline) | 0.214 ± 0.002 | 0.663 ± 0.007 | 0.215 ± 0.004 | 0.376 ± 0.007 | – | – |

The p-values come from a corrected paired t-test on 5 folds and are only indicative.

- **Gradient boosting is selected.** It beats the baseline on all 5 folds and catches 187 more early readmissions for the same number of flagged encounters (3,606 against 3,419, of 9,098). The gain is real but modest, and the ensemble does not improve on it.
- **About 8 variables are enough.** With embedded selection, the PR-AUC is 0.225 against 0.230 with all 43, within the tolerance of 0.005 fixed in advance. `number_inpatient` and `discharge_disposition_id` are by far the most important. The wrapper selection is unstable and over-fits.
- **Errors.** Recall is 98 % for encounters with 3 or more prior inpatient visits, but only 14 % with none. Encounters with no prior visit account for 71 % of the missed cases.
- **Class weighting.** Without it, boosting ranks slightly better (PR-AUC 0.233) and its probabilities are much better (Brier score 0.096 against 0.214). It is removed in week 4.

Detailed tables are in [Week_3/outputs](Week_3/outputs).

### Week 4: final evaluation on the test set

The final model is the **gradient boosting without class weighting**, with the 43 features. It was chosen on the training folds only, then evaluated once on the test set: 19,802 encounters of 13,998 patients never seen during training (prevalence 0.112). Intervals are 95 % patient-level bootstrap intervals.

| Model | PR-AUC [95 % CI] | ROC-AUC | Precision, top 20 % | Recall, top 20 % | Brier |
| --- | --- | --- | --- | --- | --- |
| **Gradient boosting, unweighted (final)** | **0.238** [0.214, 0.261] | 0.675 | 0.222 | 0.397 | **0.094** |
| Gradient boosting, balanced (week 3) | 0.235 [0.212, 0.257] | 0.675 | 0.227 | 0.406 | 0.216 |
| Gradient boosting, unweighted, 8 variables | 0.233 [0.210, 0.255] | 0.669 | 0.220 | 0.394 | 0.094 |
| Soft-voting ensemble (week 3) | 0.232 [0.209, 0.253] | 0.677 | 0.222 | 0.397 | 0.201 |
| Random forest | 0.229 [0.206, 0.252] | 0.672 | 0.217 | 0.388 | 0.172 |
| Logistic regression (week-2 baseline) | 0.220 [0.198, 0.240] | 0.667 | 0.216 | 0.387 | 0.225 |

- **Better than the baseline, modestly.** +0.019 PR-AUC (+8.5 %), paired 95 % CI [+0.010, +0.028]. In practice, flagging the top 20 % catches 879 early readmissions against 857 for the baseline (of 2,216).
- **The cross-validation was honest.** Every test PR-AUC is within about 0.006 of its cross-validation estimate.
- **Calibrated probabilities.** Mean predicted risk 0.114 for an observed rate of 0.112, calibration slope 1.04. The balanced models predict about 0.45 on average.
- **Operating point.** The fixed threshold chosen on the training folds (0.1536) flags 19.8 % of the test encounters, with a precision of 22.3 % and a recall of 39.5 %, twice the rate of random flagging.
- **Fairness.** Recall is similar for Caucasian and African American patients (39.8 % and 40.4 %), higher for women than for men (41.7 % against 37.1 %), and lower for patients aged 80 or more (36.5 %) and for encounters with missing race (10.5 %).
- **What drives the score.** Previous inpatient visits and discharge destination remain the two most important variables on the test set. Patients without prior visits remain the main blind spot (recall 14.5 %).

Full results, figures and the final report are in [Week_4](Week_4/README.md).

## AI governance

As required by the course guidelines, the [ai-governance](ai-governance) folder documents our use of generative AI:

- [PROMPT_LOG.md](ai-governance/PROMPT_LOG.md): the 5 prompts behind our highest-stakes decisions (patient split, preprocessing pipeline, metric choice, class weighting, leakage review), what the AI suggested, what we checked and why.
- [AI_AUDIT.md](ai-governance/AI_AUDIT.md): 3 cases where the AI produced flawed ML logic that we caught and corrected (class weighting that broke the probabilities, a split by encounter instead of by patient, early stopping on a random internal split), with before / after code and measured effect.

## Getting started

Requires **Python 3.13+**. We recommend [uv](https://docs.astral.sh/uv/getting-started/installation/), which installs the exact versions from `uv.lock`.

```bash
git clone https://github.com/NoePayan/diabetes-readmission-prediction.git
cd diabetes-readmission-prediction
```

### With uv (recommended)

```bash
uv sync
uv run --with jupyterlab jupyter lab
```

In VS Code, run `uv sync` and select the `.venv` interpreter as the notebook kernel.

### With pip

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install . jupyterlab
jupyter lab
```

### With conda

```bash
conda create -n ml-project-esilv python=3.13
conda activate ml-project-esilv
pip install . jupyterlab
jupyter lab
```

### Reproduce the results

Open [week2_data_preparation_baseline.ipynb](Week_2/week2_data_preparation_baseline.ipynb) and run all cells. This overwrites the files in `Week_2/outputs/`.

Then run [week3_model_development.ipynb](Week_3/week3_model_development.ipynb), which reads the files in `Week_2/outputs/`. A full run takes several hours on a laptop. Finished computations are cached in `Week_3/outputs/*.joblib`, so an interrupted run can be resumed. **Delete these files** if the data, the models or the grids change.

Finally, run [week4_final_evaluation.ipynb](Week_4/week4_final_evaluation.ipynb), which reads `Week_2/outputs/` and `Week_3/outputs/best_params.json` and takes about 45 minutes. The report is in [Week_4/report](Week_4/report) and compiles with pdfLaTeX (for example on Overleaf).

### Reuse the clean dataset

Use the saved `split` and `fold` columns so that every model is compared on the same data. From the repository root:

```python
import json
import pandas as pd

with open("Week_2/outputs/feature_config.json") as f:
    config = json.load(f)
categorical = config["categorical"]
features = config["numeric"] + categorical

data = pd.read_csv(
    "Week_2/outputs/diabetic_clean.csv.gz",
    dtype={c: "object" for c in categorical},  # admission codes are categories, not numbers
)

train = data[data["split"] == "train"]         # the test set is only used once, in week 4
X, y, folds = train[features], train["target"], train["fold"]
```

## Repository structure

```text
diabetes-readmission-prediction/
├── Week_1/
│   ├── project_specification.pdf             # Problem, objectives, evaluation plan
│   └── prompts.md                            # AI prompts, weeks 2 and 3 (in French)
├── Week_2/
│   ├── week2_data_preparation_baseline.ipynb # Cleaning, split, baselines, results
│   └── outputs/
│       ├── diabetic_clean.csv.gz
│       ├── feature_config.json
│       └── baseline_cv_results.csv
├── Week_3/
│   ├── week3_model_development.ipynb         # Models, tuning, feature selection, error analysis
│   └── outputs/                              # Result tables (.csv, .json) and caches (.joblib)
├── Week_4/
│   ├── week4_final_evaluation.ipynb          # Final decisions, single test evaluation, fairness, interpretation
│   ├── outputs/                              # Test results, frozen protocol, final model, figures
│   └── report/                               # Final report (LaTeX) and its figures
├── ai-governance/
│   ├── PROMPT_LOG.md                         # The 5 critical prompts, with our checks and reasoning
│   ├── AI_AUDIT.md                           # 3 AI errors caught and corrected ("Catch & Correct")
│   └── evidence/                             # Script and results behind AI_AUDIT case 2
├── src/ml_project_esilv/                     # Python package (placeholder)
├── diabetic_data.csv                         # Raw data
├── IDS_mapping.csv                           # Code descriptions
├── Project_Scope_Early_Readmission_Risk.docx # Business case and scope
├── Project-Guidelines-ML-2026.pdf            # Course guidelines
├── project_timeline.pdf                      # Milestones and grading
├── pyproject.toml                            # Dependencies
└── uv.lock                                   # Locked versions
```

## Roadmap

- [x] **Week 1: definition.** Topic, dataset, project specification
- [x] **Week 2: data and baseline.** Cleaning, patient-level split, baselines
- [x] **Week 3: models.** Random forest, gradient boosting, L1 logistic regression, tuning, and filter / wrapper / embedded feature selection
- [x] **Week 4: final evaluation.** Final decisions on the training folds, single test-set evaluation, fairness by age, sex and race, final report (LaTeX), AI governance files
- [ ] **Oral presentation**

## Limitations

- The data is old (1999–2008) and US-only, so results may not generalise to current patients or other hospitals.
- The final model is calibrated, but the week-2 and week-3 models trained with `class_weight="balanced"` are not: their scores rank patients but are not probabilities.
- The gain over the logistic regression is statistically clear but small in practice (22 more early readmissions caught at the top 20 % of 19,802 test encounters).
- Performance is lower for patients aged 80 or more and much lower for encounters with missing race, so the model should be monitored by subgroup.
- `discharge_disposition_id` is an important variable only known at discharge, so the model cannot be used earlier in the stay.
- The model misses most early readmissions of patients without prior inpatient visits (recall 14.5 % on the test set).
- The hyperparameter search is small, and the learning curve, weighting comparison and subset results use a configuration chosen with all 5 folds.
- Some coefficients come from rare categories and should be read carefully.
- The analysis is retrospective and shows associations, not causes.

This is an academic proof of concept, **not a medical device**. It must not be used for clinical decisions.

## References

1. J. Clore, K. Cios, J. DeShazo and B. Strack (2014). *Diabetes 130-US Hospitals for Years 1999–2008* [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C5230J>
2. B. Strack et al. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records*. BioMed Research International, 781670. <https://doi.org/10.1155/2014/781670>
