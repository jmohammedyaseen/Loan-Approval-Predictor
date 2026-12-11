# Project 010: Loan Approval Predictor

## 1. Project Overview

This project uses Machine Learning to predict whether a loan application is likely to be approved or rejected based on applicant information.

The project uses **Logistic Regression**, a supervised machine learning classification algorithm.

The main objective is to understand the complete ML workflow, from data exploration and preprocessing to model training, evaluation, saving, and making predictions on new data.

## 2. Dataset Information

- **Dataset:** Loan Approval Prediction Dataset
- **Total Rows:** 614
- **Total Columns:** 13
- **Target Column:** `Loan_Status`

### Target Values
- `Y` = Loan Approved
- `N` = Loan Rejected

### Features Used

**Numerical Features:**
- ApplicantIncome
- CoapplicantIncome
- LoanAmount
- Loan_Amount_Term
- Credit_History

**Categorical Features:**
- Gender
- Married
- Dependents
- Education
- Self_Employed
- Property_Area

`Loan_ID` was excluded from model training.

## 3. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib

## 4. Machine Learning Workflow

1. Imported the dataset using Pandas.
2. Performed Exploratory Data Analysis (EDA).
3. Checked dataset shape and information.
4. Identified missing values.
5. Checked duplicate rows and empty values.
6. Examined target class distribution.
7. Separated independent features (X) and target (y).
8. Split data into training and testing sets.
9. Used stratified sampling to maintain class distribution.
10. Identified numerical and categorical features.
11. Handled missing values using SimpleImputer.
12. Applied StandardScaler to numerical features.
13. Applied OneHotEncoder to categorical features.
14. Combined preprocessing using ColumnTransformer.
15. Created a Pipeline.
16. Trained a Logistic Regression model.
17. Evaluated the model using classification metrics.
18. Saved the trained model using Joblib.
19. Loaded the saved model and predicted a new applicant's result.

## 5. Data Preprocessing

### Numerical Features
- Missing values were handled using median imputation.
- StandardScaler was used to standardize numerical features.

### Categorical Features
- Missing values were handled using most frequent imputation.
- OneHotEncoder was used to convert categorical values into numerical representations.

### Pipeline
Scikit-learn Pipeline and ColumnTransformer were used to organize preprocessing and model training.

This ensures that the same preprocessing steps are applied during both training and prediction.

## 6. Train-Test Split

The dataset was divided into:

| Dataset | Samples |
|---|---:|
| Training Data | 491 |
| Testing Data | 123 |
| Total | 614 |

- Test size: 20%
- Random state: 42
- Stratification: Enabled

## 7. Model Used

**Algorithm:** Logistic Regression

Logistic Regression is a supervised learning algorithm used for classification problems.

In this project, it predicts one of two classes:
- Y (Approved)
- N (Rejected)

## 8. Model Evaluation Results

The model achieved the following results:

### Accuracy

**86.18%**

### Confusion Matrix

```text
[[22 16]
 [ 1 84]]
```

Assuming the class order is N followed by Y:

| Actual / Predicted | N | Y |
|---|---:|---:|
| N | 22 | 16 |
| Y | 1 | 84 |

### Classification Report

| Metric | N (Rejected) | Y (Approved) |
|---|---:|---:|
| Precision | 0.96 | 0.84 |
| Recall | 0.58 | 0.99 |
| F1-score | 0.72 | 0.91 |
| Support | 38 | 85 |

### Interpretation

- Overall accuracy is approximately 86%.
- The model correctly identifies 22 out of 38 rejected applications.
- It incorrectly predicts approval for 16 rejected applications.
- It correctly identifies 84 out of 85 approved applications.
- Recall for rejected applications is relatively low at 58%.

This shows that the model performs better at identifying approved applications than rejected applications.

## 9. Model Saving and Prediction

The trained model was saved using Joblib.

Saved file:

`loan_approval_model.pkl`

A separate Python file, `predict.py`, was created to:

1. Load the saved model.
2. Create a new applicant's input data.
3. Pass the applicant data to the model.
4. Generate a loan prediction.

The sample applicant received the prediction:

**Y (Loan Approved)**

## 10. Project Structure

```text
010_loan_approval_predictor/
│
├── data/
│   └── loan_data.csv
│
├── main.py
├── predict.py
├── loan_approval_model.pkl
└── README.md
```

## 11. How to Run the Project

### Install Required Libraries

```bash
pip install pandas numpy scikit-learn joblib
```

### Train the Model

```bash
python main.py
```

### Make a New Prediction

```bash
python predict.py
```

## 12. Key Concepts Learned

- Exploratory Data Analysis (EDA)
- Data Cleaning
- Missing Value Handling
- Numerical and Categorical Feature Selection
- Train-Test Split
- Stratified Sampling
- SimpleImputer
- StandardScaler
- OneHotEncoder
- Pipeline
- ColumnTransformer
- Logistic Regression
- Classification
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Classification Report
- Model Saving and Loading using Joblib
- Making Predictions on New Data
 