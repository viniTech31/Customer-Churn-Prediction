import pandas as pd
import joblib

from feature_engineering import create_features


# 1. Load saved model
model = joblib.load("models/churn_pipeline.joblib")

print("Model loaded successfully!")


# 2. Create new customer data
new_customers = pd.DataFrame({

    "Age": [28, 45, 35],
    "Gender": ["Male", "Female", "Male"],
    "Tenure": [12, 36, 24],
    "Usage Frequency": [20, 10, 18],
    "Support Calls": [2, 8, 3],
    "Payment Delay": [5, 20, 7],
    "Subscription Type": ["Premium", "Basic", "Standard"],
    "Contract Length": ["Annual", "Monthly", "Quarterly"],
    "Total Spend": [800, 300, 600],
    "Last Interaction": [5, 25, 10]

})


# 3. Feature Engineering
new_customers = create_features(new_customers)


# 4. Predict churn
predictions = model.predict(new_customers)

probabilities = model.predict_proba(new_customers)


# 5. Display results
new_customers["Churn Prediction"] = predictions

new_customers["Churn Probability"] = probabilities[:, 1]

new_customers["Customer Status"] = new_customers[
    "Churn Prediction"
].map({
    0: "Not Churn",
    1: "Churn"
})


print("\nCUSTOMER CHURN PREDICTIONS")
print("--------------------------")

print(
    new_customers[
        ["Churn Prediction", "Churn Probability", "Customer Status"]
    ]
)

print("\nPrediction completed successfully!")