
import pandas as pd
import joblib

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load Dataset
data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train Model
model = LogisticRegression(max_iter=10000)
model.fit(X_train, y_train)

# Evaluate Model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Model Training Completed!")
print("Model Accuracy:", accuracy * 100, "%")

# Save Model and Feature Names
joblib.dump(
    {
        "model": model,
        "feature_names": list(data.feature_names),
        "target_names": list(data.target_names)
    },
    "breast_cancer_model.pkl"
)

print("Model Saved Successfully!")
