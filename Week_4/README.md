# Week 4: Final Evaluation and Report

| File | Content |
| --- | --- |
| [week4_final_evaluation.ipynb](week4_final_evaluation.ipynb) | Last decisions (training folds only), frozen protocol, single test-set evaluation, fairness, interpretation, conclusion |
| [outputs/](outputs) | Result tables (`.csv`), `final_protocol.json`, `final_model.joblib`, figures (`figures/*.pdf` and `*.png`) |
| [report/final_report.tex](report/final_report.tex) | Final report (LaTeX, English) |
| [report/figures/](report/figures) | Figures used by the report |
| [../ai-governance/PROMPT_LOG.md](../ai-governance/PROMPT_LOG.md) | The 5 critical prompts (patient split, `Pipeline`, metric choice, class weighting, leakage review), with our checks and reasoning |
| [../ai-governance/AI_AUDIT.md](../ai-governance/AI_AUDIT.md) | "Catch & Correct" report: 3 AI errors we found and fixed, with before / after code and measured effect |

## AI governance

As required by the AI usage policy of the guidelines, the [`/ai-governance`](../ai-governance) folder at the root of the repository contains:

- **`PROMPT_LOG.md`**: the exact prompts behind the high-stakes decisions (leakage prevention, statistical tests, metric and model choice), what the AI suggested, what we verified and why we kept or changed it.
- **`AI_AUDIT.md`**: concrete cases where the AI produced flawed ML logic, how we detected it, the correction and its measured effect:
  1. `class_weight="balanced"` made the probabilities unusable (mean predicted risk 0.448 vs 0.114 observed); removed in the final model.
  2. Split by encounter instead of by patient: 41.5 % of validation encounters belonged to a patient already seen in training. Replaced by patient-grouped splits. Measured effect: small on this dataset (+0.001 PR-AUC for the tree models), but the split now answers the right question (new patients).
  3. Early stopping of the gradient boosting used a random internal split (and is switched on by default above 10,000 rows), which brought the patient leak back. Replaced by `early_stopping=False` and a tuned number of trees.
- **`evidence/`**: the script and results behind the measured effect of case 2 (`split_audit.py`, `split_audit_results.csv`). From the repository root: `python ai-governance/evidence/split_audit.py . ai-governance/evidence/split_audit_results.csv` (about 30 minutes, training rows only).

## Main results (test set, used once)

| Model | PR-AUC [95 % CI] | ROC-AUC | Recall, top 20 % | Brier |
| --- | --- | --- | --- | --- |
| **Gradient boosting, unweighted (final)** | **0.238** [0.214, 0.261] | 0.675 | 0.397 | **0.094** |
| Logistic regression (week-2 baseline) | 0.220 [0.198, 0.240] | 0.667 | 0.387 | 0.225 |

The final model beats the baseline by +0.019 PR-AUC (+8.5 %), paired 95 % CI [+0.010, +0.028]. Its probabilities are calibrated: mean predicted risk 0.114, observed 0.112.

## Reproduce

Run [week4_final_evaluation.ipynb](week4_final_evaluation.ipynb) after weeks 2 and 3. It reads `Week_2/outputs/` and `Week_3/outputs/best_params.json`, and takes about 45 minutes on a laptop.

## Compile the report

The report is plain LaTeX (standard packages only). On [Overleaf](https://www.overleaf.com): upload the `report/` folder (`final_report.tex` and `figures/`), then compile with pdfLaTeX. Locally: `pdflatex final_report.tex`, run twice so the table of contents and the references are filled in.
