import numpy as np
import joblib
import os
from django.shortcuts import render

# Base directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load model (Random Forest)
model_path = os.path.join(BASE_DIR, 'predictor/model/diabetes_model.pkl')
model = joblib.load(model_path)

def predict_diabetes(request):
    result = None
    probability = None
    confidence = None

    if request.method == "POST":
        # Collect input data (ORDER MUST MATCH TRAINING DATA)
        data = [
            float(request.POST['pregnancies']),
            float(request.POST['glucose']),
            float(request.POST['bloodpressure']),
            float(request.POST['skinthickness']),
            float(request.POST['insulin']),
            float(request.POST['bmi']),
            float(request.POST['dpf']),
            float(request.POST['age']),
        ]

        input_array = np.array(data).reshape(1, -1)

        # Random Forest → NO SCALING
        probs = model.predict_proba(input_array)[0]

        diabetes_prob = probs[1] * 100

        if diabetes_prob < 25:
            result = "Low Risk"
        elif diabetes_prob < 50:
            result = "Medium Risk"
        else:
            result = "High Risk"

        probability = round(diabetes_prob, 2)
        confidence = round(abs(probs[1] - probs[0]) * 100, 2)


    return render(
        request,
        "predictor/index.html",
        {
            "result": result,
            "probability": probability,
            "confidence": confidence,
        }
    )
