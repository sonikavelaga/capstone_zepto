import os
import warnings
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve,
    mean_absolute_error, mean_squared_error, r2_score
)
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.abspath(__file__))
CHARTS = os.path.join(BASE, "charts")
CSV_PATH = os.path.join(BASE, "titanic.csv")
REPORT_PATH = os.path.join(BASE, "analytics_report.txt")
MODEL_PATH = os.path.join(BASE, "best_pipeline.joblib")
os.makedirs(CHARTS, exist_ok=True)

def savefig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS, name), dpi=150, bbox_inches="tight")
    plt.close()

def iqr_outliers(series):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    count = int(((series < lower) | (series > upper)).sum())
    return q1, q3, lower, upper, count

def main():
    report = []
    df = sns.load_dataset("titanic")
    df.to_csv(CSV_PATH, index=False)

    report.append("PART A - PROFILING, CLEANING AND EDA")
    report.append(f"Original shape: {df.shape}\n")
    report.append("Original df.info():")
    info = []
    from io import StringIO
    buf = StringIO()
    df.info(buf=buf)
    report.append(buf.getvalue())

    report.append("Original df.describe():")
    report.append(df.describe(include="all").to_string())

    missing = (df.isna().mean() * 100)
    missing = missing[missing > 0]
    report.append("\nMissing-value percentages:")
    for col, pct in missing.items():
        report.append(f"{col}: {pct:.2f}%")

    report.append("\nCleaning decisions:")
    if "age" in df:
        df["age"] = df["age"].fillna(df["age"].median())
        report.append(f"age: {missing['age']:.2f}% missing -> 5%-30% threshold, median imputation.")
    for col in ["embarked", "embark_town"]:
        if col in df and df[col].isna().any():
            pct = missing[col]
            df = df.dropna(subset=[col])
            report.append(f"{col}: {pct:.2f}% missing -> under 5% threshold, affected rows dropped.")
    if "deck" in df:
        pct = missing["deck"]
        df["deck"] = df["deck"].astype(object).fillna("Missing")
        report.append(f"deck: {pct:.2f}% missing -> over 30%, encoded as 'Missing' category.")

    for col in ["age", "fare"]:
        plt.figure(figsize=(7, 5))
        sns.histplot(df[col], kde=True)
        plt.title(f"{col.title()} Distribution")
        savefig(f"{col}_histogram.png")
        plt.figure(figsize=(7, 5))
        sns.boxplot(x=df[col])
        plt.title(f"{col.title()} Box Plot")
        savefig(f"{col}_boxplot.png")

    aq1, aq3, al, au, ac = iqr_outliers(df["age"])
    fq1, fq3, fl, fu, fc = iqr_outliers(df["fare"])
    report.append(f"\nAge IQR: Q1={aq1:.2f}, Q3={aq3:.2f}, bounds=[{al:.2f}, {au:.2f}], outliers={ac}")
    report.append(f"Fare IQR: Q1={fq1:.2f}, Q3={fq3:.2f}, bounds=[{fl:.2f}, {fu:.2f}], outliers={fc}")

    fare_mean = df["fare"].mean()
    fare_median = df["fare"].median()
    fare_mode = df["fare"].mode().iloc[0]
    report.append(f"Fare mean={fare_mean:.4f}, median={fare_median:.4f}, mode={fare_mode:.4f}; conclusion=right-skewed because mean > median > mode.")

    sex_surv = df.groupby("sex", observed=False)["survived"].mean().mul(100)
    class_surv = df.groupby("pclass", observed=False)["survived"].mean().mul(100)
    sex_class_surv = df.groupby(["sex", "pclass"], observed=False)["survived"].mean().mul(100)

    report.append("\nSurvival by sex:")
    report.append(sex_surv.rename("survival_rate_percent").to_string())
    report.append("\nSurvival by pclass:")
    report.append(class_surv.rename("survival_rate_percent").to_string())
    report.append("\nSurvival by sex and pclass:")
    report.append(sex_class_surv.rename("survival_rate_percent").to_string())

    plt.figure(figsize=(7, 5))
    sns.barplot(x=sex_surv.index, y=sex_surv.values)
    plt.ylabel("Survival rate (%)")
    plt.title("Survival Rate by Sex")
    savefig("story_1_survival_by_sex.png")

    plt.figure(figsize=(7, 5))
    sns.barplot(x=class_surv.index.astype(str), y=class_surv.values)
    plt.xlabel("Passenger class")
    plt.ylabel("Survival rate (%)")
    plt.title("Survival Rate by Passenger Class")
    savefig("story_2_survival_by_class.png")

    plt.figure(figsize=(8, 5))
    sns.barplot(data=df, x="pclass", y="survived", hue="sex")
    plt.ylabel("Survival rate")
    plt.title("Survival by Sex and Class")
    savefig("story_3_survival_sex_class.png")

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="survived", y="fare")
    plt.xlabel("Survived")
    plt.ylabel("Fare")
    plt.title("Fare by Survival")
    savefig("story_4_fare_survival.png")

    corr_cols = ["survived", "pclass", "age", "sibsp", "parch", "fare"]
    corr = df[corr_cols].corr()
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".3f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Titanic Numeric Correlation Matrix")
    savefig("correlation_heatmap.png")

    pairs = []
    for i in range(len(corr_cols)):
        for j in range(i + 1, len(corr_cols)):
            pairs.append((corr_cols[i], corr_cols[j], corr.iloc[i, j]))
    pairs.sort(key=lambda x: abs(x[2]), reverse=True)
    report.append("\nCorrelation matrix:")
    report.append(corr.to_string())
    report.append(f"\nStrongest pair 1: {pairs[0][0]} vs {pairs[0][1]} = {pairs[0][2]:.4f}.")
    report.append(f"Strongest pair 2: {pairs[1][0]} vs {pairs[1][1]} = {pairs[1][2]:.4f}.")
    report.append("adult_male and alone are excluded because they are derived/redundant flags.")

    report.append("\nSurvival Rate by Sex interpretation: Survival differs substantially by sex, with females having a much higher survival rate than males. This indicates that sex was an important factor associated with survival in the Titanic dataset. The result forms the first major part of the survival story.")
    report.append("Survival Rate by Passenger Class interpretation: Survival varies considerably across passenger classes, with first-class passengers having the highest survival rate and third-class passengers the lowest. This suggests that passenger class was strongly associated with survival. The difference may reflect differences in resources and evacuation opportunities.")
    report.append("Survival by Sex and Class interpretation: Combining sex and passenger class reveals an important interaction between the two factors. Female passengers generally had higher survival rates than male passengers within the same class, while survival also decreased across lower passenger classes. This shows that considering both variables gives a clearer picture than examining either variable alone.")
    report.append("Fare Distribution by Survival interpretation: Fare distributions differ between passengers who survived and those who did not. Higher fares are generally associated with passengers in higher passenger classes, which also showed better survival rates. This supports the broader data story that socioeconomic position and passenger class were related to survival.")

    for col in ["age", "fare"]:
        z = (df[col] - df[col].mean()) / df[col].std()
        report.append(f"Standardization {col}: mean={z.mean():.6f}, std={z.std():.6f}")

    target = "survived"
    features = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
    X = df[features]
    y = df[target]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    class_balance = y.value_counts(normalize=True).sort_index().mul(100)
    report.append("\nClass balance (%):")
    report.append(class_balance.to_string())
    report.append("Stratification preserves survived/not-survived proportions in train and test, making evaluation more representative.")

    numeric = ["pclass", "age", "sibsp", "parch", "fare"]
    categorical = ["sex", "embarked"]

    pre = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical)
    ])

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42)
    }

    rows = []
    fitted_pipes = {}
    for name, est in models.items():
        pipe = Pipeline([("preprocessor", pre), ("model", est)])
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        prob = pipe.predict_proba(Xte)[:, 1]
        acc = accuracy_score(yte, pred)
        prec = precision_score(yte, pred, zero_division=0)
        rec = recall_score(yte, pred, zero_division=0)
        f1 = f1_score(yte, pred, zero_division=0)
        auc = roc_auc_score(yte, prob)
        rows.append({"Model": name, "Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1, "AUC": auc})
        fitted_pipes[name] = pipe

        cm = confusion_matrix(yte, pred)
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title(f"Confusion Matrix - {name}")
        savefig(f"confusion_{name.lower().replace(' ', '_')}.png")

        fpr, tpr, _ = roc_curve(yte, prob)
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
        plt.plot([0, 1], [0, 1], linestyle="--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"ROC - {name}")
        plt.legend()
        savefig(f"roc_{name.lower().replace(' ', '_')}.png")

    dt_pipe = fitted_pipes["Decision Tree"]
    feature_names = list(dt_pipe.named_steps["preprocessor"].get_feature_names_out())
    plt.figure(figsize=(22, 12))
    plot_tree(
        dt_pipe.named_steps["model"],
        feature_names=feature_names,
        class_names=["Not survived", "Survived"],
        filled=True,
        max_depth=4,
        fontsize=7
    )
    plt.title("Decision Tree")
    savefig("decision_tree.png")

    cls = pd.DataFrame(rows)
    report.append("\nClassifier comparison:")
    report.append(cls.to_string(index=False))

    imbalance_rows = []
    variants = {
        "Baseline": LogisticRegression(max_iter=2000, random_state=42),
        "class_weight='balanced'": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
    }
    for name, est in variants.items():
        pipe = Pipeline([("preprocessor", pre), ("model", est)])
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        imbalance_rows.append({
            "Strategy": name,
            "Precision": precision_score(yte, pred, zero_division=0),
            "Recall": recall_score(yte, pred, zero_division=0),
            "F1": f1_score(yte, pred, zero_division=0)
        })

    Xtr_pre = pre.fit_transform(Xtr, ytr)
    Xte_pre = pre.transform(Xte)
    smote = SMOTE(random_state=42)
    Xtr_sm, ytr_sm = smote.fit_resample(Xtr_pre, ytr)
    smote_model = LogisticRegression(max_iter=2000, random_state=42)
    smote_model.fit(Xtr_sm, ytr_sm)
    sm_pred = smote_model.predict(Xte_pre)
    imbalance_rows.append({
        "Strategy": "SMOTE training only",
        "Precision": precision_score(yte, sm_pred, zero_division=0),
        "Recall": recall_score(yte, sm_pred, zero_division=0),
        "F1": f1_score(yte, sm_pred, zero_division=0)
    })
    imb = pd.DataFrame(imbalance_rows)
    report.append("\nImbalance comparison:")
    report.append(imb.to_string(index=False))
    best_imb = imb.loc[imb["F1"].idxmax(), "Strategy"]
    report.append(f"Imbalance conclusion: {best_imb} has the highest F1 in this comparison. SMOTE is applied only to the training fold.")

    grid_pipe = Pipeline([
        ("preprocessor", pre),
        ("model", RandomForestClassifier(oob_score=True, random_state=42, n_jobs=-1))
    ])
    grid = GridSearchCV(
        grid_pipe,
        {
            "model__n_estimators": [100, 200],
            "model__max_depth": [5, 10, None],
            "model__max_features": ["sqrt", "log2"]
        },
        scoring="f1",
        cv=5,
        n_jobs=-1
    )
    grid.fit(Xtr, ytr)
    best_rf = grid.best_estimator_
    report.append(f"\nRF best parameters: {grid.best_params_}")
    report.append(f"RF best CV F1: {grid.best_score_:.6f}")
    report.append(f"RF OOB score: {best_rf.named_steps['model'].oob_score_:.6f}")

    reg_features = ["survived", "pclass", "sex", "age", "sibsp", "parch", "embarked"]
    Xr = df[reg_features]
    yr = df["fare"]
    Xrt, Xre, yrt, yre = train_test_split(Xr, yr, test_size=0.2, random_state=42)
    reg_num = ["survived", "pclass", "age", "sibsp", "parch"]
    reg_cat = ["sex", "embarked"]
    reg_pre = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), reg_num),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), reg_cat)
    ])
    reg_pipe = Pipeline([("preprocessor", reg_pre), ("model", LinearRegression())])
    reg_pipe.fit(Xrt, yrt)
    rp = reg_pipe.predict(Xre)
    mae = mean_absolute_error(yre, rp)
    rmse = np.sqrt(mean_squared_error(yre, rp))
    r2 = r2_score(yre, rp)
    p = len(reg_pipe.named_steps["preprocessor"].get_feature_names_out())
    n = len(yre)
    adj = 1 - (1 - r2) * (n - 1) / (n - p - 1)

    residuals = yre - rp
    plt.figure(figsize=(7, 5))
    sns.scatterplot(x=rp, y=residuals)
    plt.axhline(0, linestyle="--")
    plt.xlabel("Predicted Fare")
    plt.ylabel("Residual")
    plt.title("Regression Residual Plot")
    savefig("regression_residuals.png")
    hetero_corr = np.corrcoef(np.abs(residuals), rp)[0, 1]
    hetero = abs(hetero_corr) > 0.3
    report.append(f"\nRegression: MAE={mae:.6f}, RMSE={rmse:.6f}, R2={r2:.6f}, Adjusted R2={adj:.6f}")
    report.append(f"Heteroscedasticity conclusion: {'suggested' if hetero else 'not strongly suggested'} by the residual plot; abs(residual)-prediction correlation={hetero_corr:.4f}.")

    final_cls = cls.copy()
    final_cls["Model Type"] = "Classification"
    final_cls["MAE"] = np.nan
    final_cls["RMSE"] = np.nan
    final_cls["R2"] = np.nan
    final_cls["Adjusted R2"] = np.nan
    reg_row = pd.DataFrame([{
        "Model": "Multivariate Linear Regression",
        "Accuracy": np.nan,
        "Precision": np.nan,
        "Recall": np.nan,
        "F1": np.nan,
        "AUC": np.nan,
        "Model Type": "Regression",
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Adjusted R2": adj
    }])
    final = pd.concat([final_cls, reg_row], ignore_index=True)
    report.append("\nFinal comparison table:")
    report.append(final.to_string(index=False))

    best_classifier = cls.sort_values("F1", ascending=False).iloc[0]
    report.append(
        f"\nFinal recommendation: Deploy {best_classifier['Model']}. It has the highest classifier F1 "
        f"({best_classifier['F1']:.4f}), with accuracy {best_classifier['Accuracy']:.4f}, "
        f"precision {best_classifier['Precision']:.4f}, recall {best_classifier['Recall']:.4f}, "
        f"and AUC {best_classifier['AUC']:.4f}. These metrics indicate the strongest overall balance "
        "for the classification task. Regression metrics are a separate group and are not directly "
        "comparable with classification metrics."
    )

    joblib.dump(best_rf, MODEL_PATH)
    reloaded = joblib.load(MODEL_PATH)
    raw_sample = Xte.head(5)
    reload_pred = reloaded.predict(raw_sample)
    report.append("\nSaved complete pipeline: best_pipeline.joblib")
    report.append("Reload check: joblib.load succeeded and predictions were produced from raw unprocessed feature rows.")
    report.append(f"Reloaded predictions: {reload_pred.tolist()}")

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(report))

    print("Analytics pipeline complete.")
    print(f"Rows: {len(df)}")
    print(f"CSV: {CSV_PATH}")
    print(f"Report: {REPORT_PATH}")
    print(f"Model: {MODEL_PATH}")

if __name__ == "__main__":
    main()
