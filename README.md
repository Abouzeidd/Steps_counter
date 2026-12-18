# Step Counter Trend Analyzer

Predicting the number of steps a user will take **tomorrow** from their recent activity history.
CSCI417 Machine Learning Project, Nile University (Sports & Fitness track).

![Status](https://img.shields.io/badge/Phase%201-done-brightgreen) ![Status](https://img.shields.io/badge/Milestone%202-in%20progress-orange) ![Python](https://img.shields.io/badge/python-3.10%2B-blue)

---

## Table of Contents
1. [Overview](#overview)
2. [Project Status](#project-status)
3. [Dataset](#dataset)
4. [Phase 1 Summary](#phase-1-summary)
5. [Milestone 2 Plan](#milestone-2-plan)
6. [Repository Structure](#repository-structure)
7. [Getting Started](#getting-started)
8. [Team Workflow](#team-workflow)
9. [Results](#results)
10. [Deliverables](#deliverables)
11. [Data Privacy](#data-privacy)

---

## Overview

Daily step counts are a simple indicator of physical activity. This project turns raw, timestamped step sessions exported from Apple Health into a clean daily dataset, then builds and compares regression models that predict `next_day_steps`.

- **Task:** regression (target: `next_day_steps`)
- **Users:** 21 anonymized participants
- **Model-ready samples:** 3,573
- **Features:** 7 historical and calendar-based predictors

## Project Status

| Phase | Scope | Status |
|---|---|---|
| Phase 1 | Preprocessing, feature engineering, EDA, outlier inspection | Done |
| Milestone 2 | 5+ models, tuning, evaluation, error analysis, IEEE paper | In progress |
| Bonus | Benchmark on 2 extra datasets (up to +3 marks) | Optional |

Track the work in the [Issues](../../issues) and [Milestones](../../milestones) tabs.

## Dataset

Source: Apple Health step-count exports from iPhones, converted to CSV with pandas and merged into one master file.

| Item | Value |
|---|---|
| Original session records | 175,182 (21 users, 21 export files) |
| Valid sessions | 175,181 (1 removed: end time before start time) |
| Daily records after aggregation | 3,762 |
| Model-ready samples | 3,573 |
| Missing values (final) | 0 |

Raw columns: `start`, `end`, `steps`, `user_id`, `file`.

### Engineered features

| Feature | Description |
|---|---|
| `daily_steps` | Total steps on the current day |
| `previous_day_steps` | Steps on the previous day |
| `avg_last_3_days` | Rolling 3-day average (including today) |
| `avg_last_7_days` | Rolling 7-day average (including today) |
| `steps_last_week` | Steps six days before today (same weekday as tomorrow, one week earlier) |
| `tomorrow_day_of_week` | Weekday of the predicted day (Monday = 0 ... Sunday = 6) |
| `sessions_today` | Number of sessions that started today |

**Target:** `next_day_steps`, the following day's step count.

## Phase 1 Summary

- Timestamps converted and validated; same-minute sessions (41,512) kept.
- Overlapping sessions (19,276) **flagged but not deleted**, since overlap is not proof of double-counting.
- 719 sessions crossing midnight were split proportionally across the two days, and totals were verified to match.
- Daily aggregation per user, with consecutive-date coverage verified for all 21 users.
- First 7 and last 2 days per user excluded to avoid partial-day and incomplete-history effects.
- 79 potential outlier days (per-user IQR rule) kept for evaluation.

**Known limitations**
- Heavy overlap for some users (user_11 39.97%, user_03 34.50%, user_14 25.03%, user_06 24.18%) may inflate their daily totals.
- Minute-resolution timestamps make session duration unreliable as a feature.
- 312 identical-looking rows are kept pending verification against source exports.

Full details: [`phase1/Step_Counter_Trend_Analyzer_Phase1_Report.pdf`](phase1/Step_Counter_Trend_Analyzer_Phase1_Report.pdf)

## Milestone 2 Plan

**Rules for everyone:** `random_state=42`, the same split files, the same metrics, and all preprocessing fitted on training data only inside a scikit-learn `Pipeline`.

| Decision | Choice |
|---|---|
| Split | Chronological 70/15/15 within each user, saved as index files |
| Tuning | `TimeSeriesSplit(n_splits=5)` on the training set only |
| Metrics | MAE, RMSE, R2 (mean +/- std over CV folds) |
| `user_id` | Not used as a feature in the main models |
| Baselines | Dummy (mean), Persistence (tomorrow = today), Linear Regression |
| Models | Ridge, kNN, Random Forest, Gradient Boosting, SVR, MLP |
| Extra experiment | 3-class classification (Low / Moderate / High) with Logistic Regression and Random Forest Classifier |

### Roles

| Student | Responsibility |
|---|---|
| Student 1 | Split, `utils.py`, baselines, Ridge, results tables, final integration and submission |
| Student 2 | Random Forest, Gradient Boosting, feature importance, Methods section |
| Student 3 | kNN, SVR, learning curve, Dataset and Related Work sections |
| Student 4 | MLP, classification experiment, error analysis, Abstract, Introduction and Discussion |

### Timeline

| Days | Stage |
|---|---|
| 1-2 | Split, `utils.py`, requirements pushed to `main` |
| 3-4 | Baselines complete; model work starts |
| 5-8 | All models tuned and logged (hard deadline: end of Day 8) |
| 9-10 | Tables and figures, error analysis |
| 11-13 | IEEE paper writing |
| 14-15 | Notebook rerun, single test-set run, submission |

## Repository Structure

```
Steps_counter/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── steps_model_ready.csv      # model-ready dataset (Phase 1 output)
│   ├── train_idx.csv              # split index files
│   ├── val_idx.csv
│   └── test_idx.csv
├── phase1/
│   ├── Project_NoteBook.ipynb     # Phase 1 notebook
│   └── Step_Counter_Trend_Analyzer_Phase1_Report.pdf
├── src/
│   └── utils.py                   # shared pipeline, metrics, logging helpers
├── notebooks/
│   ├── ridge.ipynb
│   ├── random_forest.ipynb
│   ├── gradient_boosting.ipynb
│   ├── knn.ipynb
│   ├── svr.ipynb
│   ├── mlp.ipynb
│   └── classification.ipynb
├── models.ipynb                   # final merged notebook (runs top to bottom)
├── results/                       # one CSV per model + combined table
├── figures/                       # T1, T2, F1-F6 exports
└── paper/                         # IEEE paper sources and references
```

## Getting Started

```bash
git clone https://github.com/Abouzeidd/Steps_counter.git
cd Steps_counter
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

Minimal example once `src/utils.py` is in place:

```python
from src.utils import load_data, build_pipeline, evaluate
from sklearn.ensemble import RandomForestRegressor

X_train, y_train, X_val, y_val, X_test, y_test = load_data()
pipe = build_pipeline(RandomForestRegressor(random_state=42), scale=False)
pipe.fit(X_train, y_train)
print(evaluate(y_val, pipe.predict(X_val)))
```

## Team Workflow

1. Pick your `student-N` label in the Issues tab and start with issues marked `blocker`.
2. Create your own branch: `git checkout -b studentN/<short-topic>`.
3. Commit small and often, with clear messages.
4. Open a Pull Request into `main`; Student 1 reviews and merges.
5. Every model writes `results/<model>.csv` with these columns:

   `model, default_score, tuned_score, cv_mean, cv_std, train_time, val_MAE, val_RMSE, val_R2`

**Definition of Done for a model:** code runs, tuning done on train only, results CSV written, model paragraph written, PR reviewed.

**Hard rules**
- The test set is used **once**, at the end, for the final model only.
- Never tune on the test set.
- Use the shared pipeline from `utils.py`; do not fit scalers outside it.

## Results

To be filled as models are completed.

| Model | Family | Val MAE | Val RMSE | Val R2 | CV mean +/- std | Train time (s) |
|---|---|---|---|---|---|---|
| Dummy (mean) | Baseline | | | | | |
| Persistence | Baseline | | | | | |
| Linear Regression | Baseline | | | | | |
| Ridge | Linear | | | | | |
| kNN | Instance-based | | | | | |
| Random Forest | Tree ensemble | | | | | |
| Gradient Boosting | Tree ensemble | | | | | |
| SVR | Kernel | | | | | |
| MLP | Neural | | | | | |

Final test score of the selected model (reported once): _pending_

## Deliverables

- [ ] `paper.pdf`: IEEE two-column, 5-7 pages plus appendix
- [ ] `models.ipynb`: runs top to bottom with outputs saved
- [ ] `data/`: cleaned data and split index files
- [ ] `results/`: CSV logs of all scores
- [ ] `requirements.txt` with `random_state=42` used everywhere

## Data Privacy

The data comes from anonymized Apple Health exports. **Do not commit raw Apple Health XML exports** (`export.xml`, the `data/` folder of XML files used by `extract.py`): they can contain personal health information and identifiers. Only the processed CSV files listed above belong in this repository.

## Team

CSCI417 Machine Learning Project, Nile University. Team members are listed in the paper's contribution statement.
