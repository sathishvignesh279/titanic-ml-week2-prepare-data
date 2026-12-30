"""Week 2 — Prepare the Titanic Dataset for Machine Learning.

Standalone script performing leak-free preprocessing:
- Feature selection (7 non-redundant columns)
- Stratified 80/20 train/test split
- Median imputation (age) & mode imputation (embarked) fit on train only
- One-hot encoding (sex, embarked)
- StandardScaler (age, sibsp, parch, fare)
"""

import numpy as np
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42


def main() -> None:
    df = sns.load_dataset("titanic")
    feature_cols = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
    X = df[feature_cols].copy()
    y = df["survived"].copy()

    print("Step 1 (Feature Selection): Kept 7 non-redundant columns to prevent leakage from duplicate fields like 'alive' or 'adult_male'.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Step 2 (Stratified 80/20 Split): Split {len(X)} rows into {len(X_train)} train and {len(X_test)} unseen test rows preserving {y.mean()*100:.1f}% survival rate.")

    age_median = float(X_train["age"].median())
    embarked_mode = str(X_train["embarked"].mode()[0])
    print(f"Step 3 (Median Imputation - age): Filled missing ages with training median ({age_median:.1f} yrs) to resist skew and avoid data leakage.")
    print(f"Step 4 (Mode Imputation - embarked): Filled missing ports with training mode ('{embarked_mode}') because embarked is categorical.")

    numeric_cols = ["age", "sibsp", "parch", "fare"]
    categorical_cols = ["sex", "embarked"]
    passthrough_cols = ["pclass"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_cols),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))]), categorical_cols),
        ],
        remainder="passthrough",
    )

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    enc_names = list(preprocessor.named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(categorical_cols))
    final_features = numeric_cols + enc_names + passthrough_cols

    print("Step 5 (One-Hot Encoding - sex, embarked): Converted text categories to binary numeric columns without false ordinal order.")
    print("Step 6 (StandardScaler - age, sibsp, parch, fare): Rescaled numeric columns to mean=0, std=1 using training-set stats only.")
    print(f"\nProcessed shapes -> X_train: {X_train_proc.shape}, X_test: {X_test_proc.shape}")
    print(f"Final columns ({len(final_features)}): {final_features}")
    print(f"Remaining NaNs -> train: {int(np.isnan(X_train_proc).sum())}, test: {int(np.isnan(X_test_proc).sum())}")


if __name__ == "__main__":
    main()
