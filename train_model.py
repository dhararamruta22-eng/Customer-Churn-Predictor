import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("Telco-Customer-Churn.csv")

# Drop customerID (not useful)
df = df.drop("customerID", axis=1)

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors='coerce')
df = df.dropna()

# Convert target column (Churn) to 0/1
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# Encode categorical columns
encoders = {}
for col in df.select_dtypes(include="object").columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# Create tenure group (new feature)
df["tenure_group"] = pd.cut(df["tenure"], bins=[0,12,24,48,72], 
                           labels=["0-1yr","1-2yr","2-4yr","4-6yr"])

# Encode it
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
df["tenure_group"] = le.fit_transform(df["tenure_group"])

# Split data
#X = df.drop("Churn", axis=1)
X = df[["gender", "tenure", "MonthlyCharges", "Contract"]]
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = RandomForestClassifier(class_weight="balanced")
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Detailed report
print(classification_report(y_test, y_pred))

# Save model
pickle.dump(model, open("customer_churn_model.pkl", "wb"))

# Save encoders
pickle.dump(encoders, open("churn_encoders.pkl", "wb"))

print("Model trained and saved successfully!")


importance = pd.Series(model.feature_importances_, index=X.columns)
importance.sort_values().plot(kind='barh')
plt.title("Feature Importance")
plt.show()