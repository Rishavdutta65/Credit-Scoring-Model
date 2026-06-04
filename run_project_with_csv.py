from data_preparation import load_and_prepare_data
from model_training import train_models
from model_evaluation import evaluate_model

csv_path = r"C:\Users\Rishav Dutta\OneDrive\Documents\archive\credit_score.csv"
X_train, X_test, y_train, y_test, preprocessor = load_and_prepare_data(csv_path=csv_path)
print("Prepared data shapes:")
print("X_train", X_train.shape)
print("X_test", X_test.shape)
print("y_train", y_train.shape)
print("y_test", y_test.shape)
models = train_models(X_train, y_train, preprocessor)
for name, model in models.items():
    metrics = evaluate_model(model, X_test, y_test)
    print(f"\n=== {name} Evaluation ===")
    print(metrics["classification_report"])
    print("Confusion matrix:")
    print(metrics["confusion_matrix"])
    if metrics["roc_auc"] is not None:
        print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    else:
        print("ROC-AUC not available for this model.")
