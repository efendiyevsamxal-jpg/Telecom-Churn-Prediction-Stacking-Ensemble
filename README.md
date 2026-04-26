Telecom Customer Churn Prediction via Advanced Ensemble Learning
📌 Project Overview

This project focuses on predicting customer churn in the telecom industry using advanced machine learning techniques.

The main objective is to classify whether a customer will leave the service (Churn) based on demographic, behavioral, and service-related features.

To achieve high predictive performance, multiple machine learning models were developed, optimized, and combined using ensemble learning techniques such as Voting and Stacking.

The project follows a complete end-to-end machine learning pipeline, including:

Exploratory Data Analysis (EDA)
Data preprocessing
Model-specific preprocessing
Training multiple classification models
Hyperparameter optimization using Optuna
Feature importance analysis
Model interpretability using SHAP
Ensemble learning (Voting & Stacking)

Libraries Used
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
lightgbm
catboost
optuna
shap

Data Preprocessing
🔹 Data Cleaning
Removed unnecessary columns
Converted target variable:
"Yes" → 1
"No" → 0

Dataset Splitting (Model-Based)

To apply model-specific preprocessing, multiple datasets were created:

data_lr_knn_rf → for Logistic Regression, KNN, Random Forest
data_xgb_cb_cbc → for XGBoost, CatBoost
data_xgb_cb_lgbm → for XGBoost, LightGBM

Missing Value Handling
tenure → filled with 0
Categorical variables → filled with mode
Numerical variables → filled with median

👉 This approach helps:

Reduce the effect of outliers
Preserve data distribution

Model-Specific Preprocessing
📌 Logistic Regression
Feature selection applied
Multicollinearity checked
Encoding applied

KNN
Scaling applied
One-Hot Encoding used
Outlier treatment applied
Correlation analysis performed
VIF used to remove multicollinearity

Random Forest
Label Encoding applied
No scaling required
Outliers retained

XGBoost / LightGBM
Label Encoding applied
Models handle interactions internally

CatBoost
Raw categorical features used directly
No encoding required

Input & Output Preparation
output = data['Churn']

Inputs created separately for each model:

inputs_lr
inputs_knn
inputs_rf
inputs_xgb_cb_lgbm
inputs_cbc

Default Models

The following models were trained with default parameters:

Logistic Regression
KNN
Random Forest
XGBoost
LightGBM
CatBoost
CatBoost (categorical)
Evaluation Metrics:
ROC-AUC
Gini Score

Hyperparameter Optimization (Optuna)

Hyperparameter tuning was performed for:

KNN
Random Forest
XGBoost
LightGBM
CatBoost

👉 Using Optuna:

Best parameters were found
Model performance improved significantly

Feature Importance

Feature importance was extracted from the best-performing model:
best_xgb_model.feature_importances_
Important features were selected
Features with low importance were removed

SHAP Analysis

SHAP was used to interpret model predictions:
explainer = shap.TreeExplainer(best_xgb_model)
shap_values = explainer.shap_values(X_train)

SHAP Insights:
Identified feature impact on churn prediction
Determined which variables increase or decrease churn
Provided visual explanation of model decisions

Final Dataset (Selected Features)
new_inputs = important_features_df['Feature'].tolist()

fin_input = data_xgb_cb_lgbm[new_inputs]
fin_output = data_xgb_cb_lgbm['Churn']

X_train_fin, X_test_fin, y_train_fin, y_test_fin = train_test_split(...)

Final Model (Optimized XGBoost)
best_xgb_model_fin = XGBClassifier(**best_params)
Final evaluation:
train_and_evaluate_model(
    'XGB optimized for selected features',
    best_xgb_model_fin,
    X_train_fin,
    y_train_fin,
    X_test_fin,
    y_test_fin
)
The optimized XGBoost model achieved the best balance between performance and generalization.

Ensemble Learning
1️⃣ Voting Classifier
Combined RF, XGB, CatBoost, and LGBM using a hard voting strategy to stabilize predictions.

2️⃣ Stacking Classifier
The final and most powerful model:

Base Models: Multiple high-performing classifiers.

Meta-Model: XGBoost.

Method: predict_proba with 5-fold Cross-Validation.

Conclusion
Model-specific preprocessing was key to improving individual model performance.

Optuna provided a systematic way to reach the best accuracy.

SHAP added a layer of business intelligence by explaining model decisions.

Stacking Ensemble emerged as the superior solution, providing the best generalization on unseen data.
