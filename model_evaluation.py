from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, digits=4)
    cm = confusion_matrix(y_test, y_pred)
    auc = None
    try:
        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, y_score)
    except Exception:
        auc = None

    return {
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "roc_auc": float(auc) if auc is not None else None,
    }


def print_evaluation_summary(name: str, metrics: dict):
    print(f"\n=== {name} Evaluation ===")
    print(metrics["classification_report"])
    print("Confusion matrix:")
    print(metrics["confusion_matrix"])
    if metrics["roc_auc"] is not None:
        print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    else:
        print("ROC-AUC not available for this model.")
