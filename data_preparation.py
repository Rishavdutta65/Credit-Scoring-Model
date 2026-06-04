import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


def create_synthetic_data(n_samples: int = 500) -> pd.DataFrame:
    import numpy as np

    rng = np.random.default_rng(42)
    income = rng.normal(55000, 18000, size=n_samples).clip(10000, 200000)
    debt = rng.normal(15000, 12000, size=n_samples).clip(0, 120000)
    credit_history_years = rng.integers(0, 25, size=n_samples)
    past_defaults = rng.poisson(0.4, size=n_samples)
    loan_amount = rng.normal(18000, 15000, size=n_samples).clip(0, 120000)
    employment_status = rng.choice(["employed", "self-employed", "unemployed", "student"], size=n_samples, p=[0.6, 0.15, 0.15, 0.1])
    payment_history = rng.choice(["good", "average", "poor"], size=n_samples, p=[0.7, 0.2, 0.1])

    risk_score = (
        0.35 * (income / 100000)
        - 0.3 * (debt / 50000)
        + 0.2 * (credit_history_years / 20)
        - 0.25 * (past_defaults / 3)
        - 0.2 * (loan_amount / 50000)
        + 0.15 * np.where(employment_status == "employed", 1, 0)
        + 0.1 * np.where(payment_history == "good", 1, 0)
        - 0.1 * np.where(payment_history == "poor", 1, 0)
    )
    probability = 1 / (1 + np.exp(-risk_score))
    creditworthy = (probability > 0.5).astype(int)

    return pd.DataFrame(
        {
            "income": income,
            "debt": debt,
            "credit_history_years": credit_history_years,
            "past_defaults": past_defaults,
            "loan_amount": loan_amount,
            "employment_status": employment_status,
            "payment_history": payment_history,
            "creditworthy": creditworthy,
        }
    )


def build_preprocessing_pipeline(numeric_features, categorical_features) -> ColumnTransformer:
    transformers = []

    if numeric_features:
        numeric_transformer = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", numeric_transformer, numeric_features))

    if categorical_features:
        categorical_transformer = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("cat", categorical_transformer, categorical_features))

    return ColumnTransformer(transformers=transformers)


def load_and_prepare_data(csv_path: str = None, test_size: float = 0.2, random_state: int = 42):
    if csv_path:
        df = pd.read_csv(csv_path)
    else:
        df = create_synthetic_data(n_samples=800)

    if "creditworthy" in df.columns:
        target_col = "creditworthy"
    elif "DEFAULT" in df.columns:
        target_col = "DEFAULT"
    elif "CREDIT_SCORE" in df.columns:
        target_col = "CREDIT_SCORE"
    else:
        raise ValueError(
            "No target column found in the CSV. Expected one of: creditworthy, DEFAULT, CREDIT_SCORE."
        )

    drop_cols = [target_col]
    if "CUST_ID" in df.columns:
        drop_cols.append("CUST_ID")

    X = df.drop(columns=drop_cols)
    y = df[target_col]

    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    preprocessor = build_preprocessing_pipeline(numeric_features, categorical_features)
    return X_train, X_test, y_train, y_test, preprocessor


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, preprocessor = load_and_prepare_data()
    print("Prepared data shapes:")
    print("X_train", X_train.shape)
    print("X_test", X_test.shape)
    print("y_train", y_train.shape)
    print("y_test", y_test.shape)
