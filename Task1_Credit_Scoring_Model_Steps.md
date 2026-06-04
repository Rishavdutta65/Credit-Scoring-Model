# Task 1: Credit Scoring Model - Step by Step

## Objective
Predict an individual's creditworthiness using past financial data.

## Step-by-Step Plan

1. Define the problem
   - Identify whether creditworthiness is a binary or multi-class classification task.
   - Typical target labels: `good` / `bad`, `approved` / `rejected`, or numeric risk categories.

2. Collect or prepare data
   - Use a dataset with financial history features such as:
     - income
     - debt amount
     - credit history length
     - number of past defaults
     - loan amount
     - payment history / delinquencies
     - employment status
   - If no real dataset is available, create a synthetic dataset with these columns.

3. Explore the data
   - Inspect feature distributions and missing values.
   - Check class balance for the target label.
   - Visualize relationships between features and creditworthiness.

4. Clean and preprocess data
   - Handle missing values by imputation or row removal.
   - Convert categorical features to numeric form using one-hot encoding or label encoding.
   - Scale numeric features if needed (standardization or normalization).
   - Split data into training and validation/test sets.

5. Engineer features
   - Create new features if useful, such as debt-to-income ratio or credit utilization rate.
   - Remove redundant or low-importance columns.
   - Optionally use feature selection techniques.

6. Choose model(s)
   - Start with simple classifiers:
     - Logistic Regression
     - Decision Tree
     - Random Forest
   - Optionally compare with other models like XGBoost, SVM, or Gradient Boosting.

7. Train the model(s)
   - Fit the model on training data.
   - Use cross-validation or grid search to tune hyperparameters.

8. Evaluate model performance
   - Use classification metrics:
     - Accuracy
     - Precision
     - Recall
     - F1-score
     - ROC-AUC
   - Analyze confusion matrix to understand false positives and false negatives.

9. Interpret results
   - Identify the most important features for credit scoring.
   - If using tree-based models, inspect feature importance.
   - Compare metrics across models and choose the best one.

10. Document findings and next steps
    - Summarize which features mattered most.
    - Note any data limitations or class imbalance issues.
    - Recommend improvements for future iterations.

## Recommended File Structure

- `data/`
  - `credit_data.csv` (or a synthetic dataset)
- `notebooks/`
  - `credit_scoring_exploration.ipynb`
- `src/`
  - `data_preparation.py`
  - `model_training.py`
  - `model_evaluation.py`
- `Task1_Credit_Scoring_Model_Steps.md`

## Example Python Workflow

1. Load data with pandas.
2. Preprocess with `SimpleImputer` and `OneHotEncoder`.
3. Train with `LogisticRegression` or `RandomForestClassifier`.
4. Evaluate using `classification_report` and `roc_auc_score`.

## Key Notes

- Focus on proper data preparation and feature engineering.
- Use metrics beyond accuracy when classes are imbalanced.
- A strong baseline model helps guide future improvements.
