from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from data_preparation import load_and_prepare_data
from model_evaluation import evaluate_model, print_evaluation_summary


def train_models(X_train, y_train, preprocessor):
    models = {
        "Logistic Regression": Pipeline(
            [
                ("preprocessor", preprocessor),
                ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=100,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)

    return models


def main():
    X_train, X_test, y_train, y_test, preprocessor = load_and_prepare_data()
    print("Training models...")
    models = train_models(X_train, y_train, preprocessor)

    for name, model in models.items():
        metrics = evaluate_model(model, X_test, y_test)
        print_evaluation_summary(name, metrics)


if __name__ == "__main__":
    main()
