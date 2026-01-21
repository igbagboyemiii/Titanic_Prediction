import os
print("Current working directory:", os.getcwd())
print("Files in folder:", os.listdir())
from flask import Flask, render_template, request
import numpy as np
import joblib
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load trained Titanic survival model
model = load_model("titanic_survival_model.h5")

# Load scaler (if used)
scaler = joblib.load("scaler.pkl")

# Feature names
feature_labels = [
    "Pclass", "Sex (0=male,1=female)", "Age", "SibSp",
    "Parch", "Fare", "Embarked_Q", "Embarked_S"
]

@app.route('/')
def home():
    # Pass feature labels to the template
    return render_template('index.html', feature_labels=feature_labels)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Extract feature values from form
        features = []
        for label in feature_labels:
            value = float(request.form[label])
            features.append(value)

        features = np.array(features).reshape(1, -1)

        # Scale features
        features = scaler.transform(features)

        # Make prediction
        prediction = model.predict(features)[0][0]

        if prediction >= 0.5:
            result = "Survived"
        else:
            result = "Did Not Survive"

        return render_template(
            'index.html',
            feature_labels=feature_labels,
            prediction_text=f"Prediction Result: {result}"
        )

    except Exception as e:
        return render_template(
            'index.html',
            feature_labels=feature_labels,
            prediction_text="Error in prediction. Please check your input values."
        )

if __name__ == "__main__":
    app.run(debug=True)
