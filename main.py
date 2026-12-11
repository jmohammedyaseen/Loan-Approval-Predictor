import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder

from sklearn.pipeline import Pipeline

from sklearn.compose import ColumnTransformer

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score,confusion_matrix,classification_report

import joblib
 

data = pd.read_csv("data/loan_data.csv")

print("\ndata information\n")
print(data)

print(data.head())

print(data.shape)

data.info()


print("\nmissing values :")
print(data.isnull().sum())

print("\nduplicated values :")
print(data.duplicated().sum())

print("\nEMPTY VALUES :")
print(data["Dependents"].str.strip().eq("").sum())

print(data["Loan_Status"].value_counts())
print(data["Loan_Status"].value_counts(normalize=True)*100)

x = data.drop(columns=["Loan_ID","Loan_Status"])
y = data["Loan_Status"]

print("\nx shape :",x.shape)
print("y shape :",y.shape)

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)

print("\n x train shape :",x_train.shape)
print(" x test shape :",x_test.shape)
print(" y train shape :",y_train.shape)
print(" y test shape :",y_test.shape)

numerical_features = x_train.select_dtypes(include= ["number"]).columns.tolist()
categorical_features = x_train.select_dtypes(exclude= ["number"]).columns.tolist()

print("\n NUMERICAL FEATURES = ",numerical_features)
print("\n CATEGORICAL FEATURES = ",categorical_features)

numerical_pipeline = Pipeline(steps=[(
    "imputer",SimpleImputer(strategy = "median")),
    ("scaler",StandardScaler())
   
])

categorical_pipeline = Pipeline(steps=[
    ("imputer",SimpleImputer(strategy = "most_frequent")),
    ("encoder",OneHotEncoder(handle_unknown="ignore"))
])


prepocessor = ColumnTransformer(transformers=[
    ("num",numerical_pipeline,numerical_features),
    ("cat",categorical_pipeline,categorical_features)
])

model = Pipeline(steps = [
    ("prepocessor",prepocessor),
    ("classifier",LogisticRegression(max_iter=1000))
])


model.fit(x_train,y_train)

print("\nMODEL TRAINING COMPLETED")


y_pred = model.predict(x_test)

print("\nPredictions:")
print(y_pred)

print("\nActual Values:")
print(y_test.values)

print("\nACCURACY:")
print(accuracy_score(y_test, y_pred))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred))

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred))

print("\nACTUAL vs PREDICTED:")
results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

print(results.head(15))

joblib.dump(model,"loan_model.pkl")


print("\nMODEL SAVED SUCCESSFULLY")