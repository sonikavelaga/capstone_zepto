# Analytics Module — Titanic

## Objective

This module implements the required Zepto analyst-to-data-scientist workflow:

load → profile → clean → EDA → standardization check → stratified split → train-only preprocessing → classification → imbalance comparison → tuning → regression → validation → save complete pipeline.

## Dataset loading

The raw Titanic dataset is loaded exactly once with:

`sns.load_dataset("titanic")`

Immediately after loading, it is saved as `analytics/titanic.csv`. All later work uses that same in-memory DataFrame. The CSV is the offline fallback for grading.

## Cleaning decisions

- `age`: 19.87% missing in the original dataset, so it is median-imputed because it is within the 5%–30% range.
- `embarked`: 0.22% missing, so affected rows are dropped because the missing rate is below 5%.
- `embark_town`: 0.22% missing, so affected rows are dropped because the missing rate is below 5%.
- `deck`: 77.22% missing, so it is not median-imputed; missing values are encoded as the category `Missing`.
- No artificial values are created for non-missing fields.

## EDA

The script produces age and fare histograms and box plots, IQR outlier counts, fare mean/median/mode and skewness, survival rates by sex, class, and sex plus class, and a correlation heatmap using exactly:

`survived, pclass, age, sibsp, parch, fare`

The boolean derived columns `adult_male` and `alone` are excluded.

The four survival-story charts each have a 2–4 sentence interpretation in `analytics_report.txt`.

Age and fare are standardized only for the exploratory sanity check. The modeling pipeline performs its own train-only scaling.

## Modeling

The train/test split is stratified on `survived` before preprocessing.

The classification preprocessing is implemented with a `ColumnTransformer` and `Pipeline` so imputers, one-hot encoder, and scaler are fit only on training data.

Three classifiers are trained on the same split:

- Logistic Regression
- Decision Tree
- Random Forest

The Decision Tree is rendered with `plot_tree`.

All classifiers are evaluated with confusion matrix, accuracy, precision, recall, F1 and ROC/AUC.

The imbalance comparison includes baseline, `class_weight='balanced'`, and SMOTE applied only to the training fold.

Random Forest tuning uses `GridSearchCV` over `n_estimators`, `max_depth`, and `max_features`. The tuned estimator is constructed with `oob_score=True`, and its OOB score is reported.

The regression side-task predicts `fare` from the other selected features and reports MAE, RMSE, R² and Adjusted R². A residual plot and heteroscedasticity conclusion are included.

The final report keeps classification and regression metrics as separate metric groups and includes a final deployment recommendation.

## Saved model

`best_pipeline.joblib` contains the complete fitted preprocessing pipeline and final Random Forest estimator.

The script reloads the artifact with `joblib.load` and predicts directly from raw, unpreprocessed feature rows.

## Installation

From the repository root:

```powershell
python -m pip install -r analytics/requirements.txt
```

## Run

```powershell
python analytics/analytics_pipeline.py
```

## Generated files

- `titanic.csv`
- `analytics_report.txt`
- `best_pipeline.joblib`
- `charts/*.png`
