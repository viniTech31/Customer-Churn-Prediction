import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from feature_engineering import create_features
from train import pipeline


# 1. Load dataset
df = pd.read_csv("data/customer_churn.csv")

# 2. Remove CustomerID
df = df.drop(columns=["CustomerID"])

# 3. Feature Engineering
df = create_features(df)

# 4. Separate features and target
X = df.drop(columns=["Churn"])
y = df["Churn"]

# 5. Cross-validation predictions
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

y_pred = cross_val_predict(pipeline, X, y, cv=cv)

# 6. Calculate metrics
accuracy = accuracy_score(y, y_pred)
precision = precision_score(y, y_pred, zero_division=0)
recall = recall_score(y, y_pred, zero_division=0)
f1 = f1_score(y, y_pred, zero_division=0)

print("\nMODEL EVALUATION RESULTS")
print("------------------------")

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))

print("\nClassification Report:")
print(classification_report(y, y_pred, zero_division=0))

# 7. Confusion Matrix
cm = confusion_matrix(y, y_pred)

print("Confusion Matrix:")
print(cm)

# 8. Save confusion matrix image
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Not Churn", "Churn"]
)

display.plot()
plt.title("Customer Churn Confusion Matrix")
plt.savefig("outputs/confusion_matrix.png")
plt.close()

# 9. Save evaluation results
with open("outputs/evaluation_results.txt", "w") as file:

    file.write("CUSTOMER CHURN MODEL EVALUATION\n")
    file.write("--------------------------------\n")

    file.write(f"Accuracy: {accuracy:.4f}\n")
    file.write(f"Precision: {precision:.4f}\n")
    file.write(f"Recall: {recall:.4f}\n")
    file.write(f"F1 Score: {f1:.4f}\n")

    file.write("\nClassification Report:\n")
    file.write(classification_report(y, y_pred))

    file.write("\nConfusion Matrix:\n")
    file.write(str(cm))

print("\nEvaluation completed successfully!")
print("Results saved in outputs folder.")