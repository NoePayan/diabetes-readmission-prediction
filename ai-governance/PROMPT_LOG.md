# PROMPT_LOG: critical AI interactions

This file documents the 5 prompts behind our highest-stakes decisions, as required by the AI usage policy. Prompts are quoted exactly as written (in French), with an English translation. They come from [`Week_1/prompts.md`](../Week_1/prompts.md) and from the later working sessions.

For each entry: the prompt, why the decision was critical, what the AI suggested, what we checked ourselves, the final decision and our reasoning.

Categories required by the guidelines: **(A)** feature engineering and leakage prevention, **(B)** statistical tests and assumption checking, **(C)** model selection, hyperparameter tuning and metric choice.

| # | Topic | Category | Week |
| --- | --- | --- | --- |
| 1 | Splitting by patient | A | 2 |
| 2 | Preprocessing inside a `Pipeline` | A | 2 |
| 3 | Metric for a rare positive class | C | 2 |
| 4 | `class_weight="balanced"` | B / C | 2, revised in 4 |
| 5 | Leakage review of the tuning notebook | A / B / C | 3 |

---

## 1. Splitting by patient (A, Week 2)

**Prompt (exact):**
> « Un même patient apparaît plusieurs fois : comment faire un split sans qu'il soit à la fois dans le train et le test ? »
> « Fais un split 80/20 par patient avec `GroupShuffleSplit` et `random_state=42`. »
> « Crée 5 folds de validation croisée groupés par patient avec `StratifiedGroupKFold`. »
> « Vérifie avec des `assert` qu'aucun patient n'est dans deux ensembles différents. »

*Translation: "The same patient appears several times: how do we split so that a patient is not in both train and test?", then the exact tools and checks to use.*

**Why it is critical:** 13,050 of the 55,992 training patients have several encounters. A random split by encounter would let the model recognise patients it has already seen, which would inflate every score.

**AI suggestion:** group every split by `patient_nbr`: `GroupShuffleSplit` for the 20 % test set, then `StratifiedGroupKFold` (5 folds, stratified on the target) for cross-validation.

**Human check:**
- Assertions in Weeks 2, 3 and 4: no patient in two folds, no patient in both train and test.
- Positive rate checked in each fold (11.43 % to 11.44 %).
- `split` and `fold` saved in the clean file, so that all models are compared on the same patients.

**Decision:** kept (Week 2, section 4).

**Our reasoning:** The model is meant to score *new* patients at discharge, so the evaluation has to reproduce that situation: every validation or test patient must be unseen during training. A first version of the code split by encounter, which breaks this (see `AI_AUDIT.md`, case 2), so we wrote this prompt with the exact tools and the checks we wanted instead of asking a vague question. We chose a fixed `random_state` and saved the fold of each row so that every model in Weeks 2 to 4 is compared on exactly the same patients. We did not trust the split code alone: the `assert` statements fail loudly if a patient ever ends up in two sets, and they run again in each notebook.

---

## 2. Preprocessing inside a `Pipeline` (A, Week 2)

**Prompt (exact):**
> « Pourquoi faut-il mettre l'imputation et la standardisation dans un `Pipeline` ? »
> « Crée un `ColumnTransformer` : imputation + `StandardScaler` pour les colonnes numériques, imputation + `OneHotEncoder` pour les colonnes catégorielles. »
> « Comment gérer les catégories rares ou jamais vues avec `OneHotEncoder` ? »

*Translation: "Why should imputation and scaling go in a Pipeline?", then build the ColumnTransformer and handle rare or unseen categories.*

**Why it is critical:** fitting the scaler, the imputer or the category list on the whole dataset before splitting is a classic silent leak.

**AI suggestion:** put every learned step inside one `Pipeline`, refitted on each training fold. Use `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50)` so that rare levels are merged within each fold.

**Human check:**
- Only row-wise operations happen before the split (age midpoint, ICD-9 grouping, `?` to missing), and each uses the row's own values only.
- Missing-rate and constant-column decisions are taken on training patients only.

**Decision:** kept (Week 2, sections 3 and 7).

**Our reasoning:** We asked *why* before asking for the code, because we wanted to be able to tell which steps are safe outside the pipeline and which are not. The rule we kept is simple: a step that learns something from several rows (a median, a mean and standard deviation, a list of categories) goes inside the pipeline; a step that only looks at one row (converting an age range to its midpoint, grouping an ICD-9 code) can be done beforehand. With one `Pipeline` object, cross-validation refits everything on each training fold automatically, so there is no way to forget a step. We kept `min_frequency=50` because many diagnosis and specialty categories are very rare: one-hot columns with a handful of patients mostly add noise, and `handle_unknown` prevents a crash when a category appears only in the validation fold.

---

## 3. Metric for a rare positive class (C, Week 2)

**Prompt (exact):**
> « Est-ce que les classes sont déséquilibrées ? Pourquoi l'accuracy est une mauvaise métrique ici ? »
> « Quelle métrique utiliser quand la classe positive est rare ? »
> « C'est quoi la différence entre PR-AUC et ROC-AUC ? »

*Translation: "Are the classes imbalanced? Why is accuracy a bad metric here? Which metric should we use when the positive class is rare? What is the difference between PR-AUC and ROC-AUC?"*

**AI suggestion:** PR-AUC as the main metric (chance level = prevalence), ROC-AUC for comparison with the literature, and precision/recall at a fixed review capacity (top 20 %) as the operational view.

**Human check:**
- The majority-class baseline confirms the problem: accuracy 0.886, but it never finds an early readmission.
- PR-AUC chance level checked: 0.114, the prevalence.
- Reference: Saito & Rehmsmeier (2015).

**Decision:** kept for the whole project.

**Our reasoning:** Only 11.4 % of encounters are followed by an early readmission, so a model that predicts "no readmission" for everyone already reaches 88.6 % accuracy while being useless; we checked this with the majority-class baseline rather than taking it on faith. We chose PR-AUC as the main metric because it focuses on the positive class, which is the one the hospital cares about, and its chance level (the prevalence) is easy to explain. We kept ROC-AUC as a second metric only because published results on this dataset report it. Finally, a hospital does not use a curve but a decision: a follow-up team can only call a limited number of patients. That is why we also report precision and recall when the top 20 % of scores are flagged, which translates directly into "how many readmissions the team would reach".

---

## 4. `class_weight="balanced"` (B / C, Week 2, revised in Week 4)

**Prompt (exact):**
> « Entraîne une régression logistique avec `class_weight="balanced"`. » / « À quoi sert `class_weight="balanced"` ? »

*Translation: "Train a logistic regression with class_weight='balanced'. What is class_weight='balanced' for?"*

**AI suggestion (Week 2):** weight the positives by about 8 so that the model does not ignore the minority class. It was applied to all models in Weeks 2 and 3.

**Human check and revision:**
- Week 3 measured the side effect: with weights, the mean predicted risk is 0.448 for a prevalence of 0.114 (Brier score 0.214).
- Week 4 compared the two versions with a rule fixed in advance. The unweighted boosting ranks as well (PR-AUC 0.233 against 0.230) and is calibrated (Brier score 0.096, calibration slope 1.04). The imbalance is already handled by the metric and by the top-20 % flagging rule.

**Decision:** **revised.** The final model is trained without class weighting (details in `AI_AUDIT.md`, case 1).

**Our reasoning:** We first kept the setting because it is the usual answer to class imbalance and it did not hurt the ranking. It became a problem when we looked at the probabilities themselves: a model that tells a clinician "45 % risk" on average when the real rate is 11 % cannot be used to explain a risk to a patient or to plan resources. We realised that weighting solves a problem we did not have: PR-AUC and the top-20 % rule both depend only on the *order* of the scores, so the minority class is already taken into account without re-weighting. To avoid choosing whichever version looked best on the test set, we fixed the decision rule in advance (keep the unweighted model if it loses less than 0.005 PR-AUC and has a lower Brier score) and applied it on the training folds only. This entry is why we now check calibration, not only discrimination, for every model.

---

## 5. Leakage review of the tuning notebook (A / B / C, Week 3)

**Prompt (exact):**
> « Vérifie qu'il n'y a pas de data leakage ou d'autre problème dans le notebook. »
> « Fais-moi un résumé des résultats et dis-moi s'ils sont bons. »

*Translation: "Check that there is no data leakage or other problem in the notebook. Summarise the results and tell me whether they are good."*

**Note:** this prompt is under-specified (the guidelines advise naming the checks to perform). We keep it in the log on purpose, as a lesson.

**Safeguards present in the Week 3 notebook:**
- Tuning and reporting on the same folds would be optimistic, so **nested cross-validation** was used.
- Feature selection must be repeated inside each outer training fold.
- `HistGradientBoostingClassifier` early stopping uses a random internal split, which separates a patient's encounters. It was disabled (`early_stopping=False`) and the number of trees tuned instead.
- A plain paired t-test on 5 overlapping folds is over-confident, so the **corrected resampled t-test** (Nadeau & Bengio, 2003) with Holm correction was used.

**Decision:** all four applied.

**Our reasoning:** Week 3 added steps that use the data to make choices (hyperparameter search, feature selection, early stopping), and each of them is a new place where validation data can leak into training. We asked for a review, but we did not accept "no leakage found" as an answer: each point above was checked in the code, and each has a measurable consequence (without nested CV the reported score would be the best of many tries on the same folds, so optimistic; early stopping would have reopened the patient leak closed in entry 1, see `AI_AUDIT.md`, case 3). The test choice matters as much as leakage: the 5 folds share most of their training data, so a plain t-test underestimates the variance and would have declared small differences significant. In hindsight this prompt was too vague: it worked only because we already knew what to look for. A better prompt names each check, for example: "list every step that uses data to make a choice, say which rows it uses, and check that they are grouped by patient". This is the approach the guidelines recommend (prompt decomposition).
