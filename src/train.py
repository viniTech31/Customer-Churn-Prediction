import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression

from feature_engineering import create_features


# 1. Load dataset
df = pd.read_csv("data/customer_churn.csv")

print("Dataset loaded successfully!")
print("Dataset Shape:", df.shape)

# 2. Remove CustomerID
df = df.drop(columns=["CustomerID"])

# 3. Feature Engineering
df = create_features(df)

# 4. Separate features and target
X = df.drop(columns=["Churn"])
y = df["Churn"]

print("\nChurn Distribution:")
print(y.value_counts())

# 5. Identify numerical and categorical columns
numerical_features = X.select_dtypes(include=["int64", "float64"]).columns
categorical_features = X.select_dtypes(include=["object"]).columns

# 6. Numerical preprocessing
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 7. Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# 8. Combine preprocessing
preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])

# 9. Complete ML Pipeline
pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("feature_selection", SelectKBest(score_func=f_classif, k=10)),
    ("classifier", LogisticRegression(max_iter=1000))
])

# 10. Cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

scoring = {
    "accuracy": "accuracy",
    "f1": "f1",
    "roc_auc": "roc_auc"
}

results = cross_validate(
    pipeline,
    X,
    y,
    cv=cv,
    scoring=scoring
)

print("\nCross Validation Results")

for metric in scoring:
    scores = results["test_" + metric]
    print(
        f"{metric.upper()}: "
        f"{scores.mean():.4f} (+/- {scores.std():.4f})"
    )

# 11. Train final model
pipeline.fit(X, y)

# 12. Save trained pipeline
joblib.dump(pipeline, "models/churn_pipeline.joblib")

print("\nModel trained and saved successfully!")