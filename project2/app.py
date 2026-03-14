from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)

# Load and preprocess dataset once at startup
DATA_PATH = "thyroid_dataset.csv"
data = pd.read_csv(DATA_PATH)
data = data.fillna(data.mean(numeric_only=True))

# Prepare features and target
X = data.drop("binaryClass", axis=1)
y = data["binaryClass"]
feature_names = X.columns.tolist()

# Train/test split (not strictly needed for prediction, but kept for consistency)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Fit scaler and model
scaler = StandardScaler().fit(X_train)
X_train_scaled = scaler.transform(X_train)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# Default values (median) for the form
default_values = X.median().to_dict()


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    inputs = default_values.copy()

    if request.method == "POST":
        # Collect feature inputs from form
        for feature in feature_names:
            raw = request.form.get(feature)
            if raw is None or raw.strip() == "":
                inputs[feature] = default_values[feature]
            else:
                try:
                    inputs[feature] = float(raw)
                except ValueError:
                    inputs[feature] = default_values[feature]

        X_new = pd.DataFrame([inputs], columns=feature_names)
        X_scaled = scaler.transform(X_new)
        pred = model.predict(X_scaled)[0]
        prediction = "Thyroid Positive" if pred == 1 else "Thyroid Negative"

    return render_template(
        "index.html",
        feature_names=feature_names,
        default_values=default_values,
        prediction=prediction,
        inputs=inputs,
    )


if __name__ == "__main__":
    app.run(debug=True)
