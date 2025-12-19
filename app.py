from flask import Flask, request, jsonify
import pickle
import pandas as pd
from tensorflow.keras.models import load_model
import numpy as np

app = Flask(__name__)

# =========================
# Load model & scaler
# =========================
with open("scaler_X.pkl", "rb") as f:
    scaler_X = pickle.load(f)

with open("scaler_y.pkl", "rb") as f:
    scaler_y = pickle.load(f)

with open("category_maps.pkl", "rb") as f:
    category_maps = pickle.load(f)

model = load_model("final_model_alo1.h5", compile=False)
feature_order = scaler_X.feature_names_in_

# =========================
# API GET test server
# =========================
@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Server is running!"})

# =========================
# API POST predict
# =========================
@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_data = request.json
        df = pd.DataFrame([input_data])

        # Tạo các feature phụ
        df['Exam_Consistency'] = abs(df['Final_Score'] - df['Midterm_Score'])
        df['Assignment_Quiz_Ratio'] = df['Assignments_Avg'] / (df['Quizzes_Avg'] + 1e-5)
        df['Engagement_Score'] = (df['Participation_Score'] + df['Projects_Score']) / 2
        df['Overall_Activity'] = (df['Attendance (%)'] + df['Study_Hours_per_Week']) / 2
        df['Stress_Sleep_Balance'] = df['Sleep_Hours_per_Night'] / (df['Stress_Level (1-10)'] + 1)

        # Encode categorical
        for col, mapping in category_maps.items():
            if col in df.columns:
                value = df[col].iloc[0].strip()
                if value not in mapping:
                    return jsonify({"error": f"Giá trị '{value}' chưa từng xuất hiện khi train ({col})"}), 400
                df[col] = mapping[value]

        X_input = df[feature_order].values.astype(float)
        X_scaled = scaler_X.transform(X_input)
        y_scaled = model.predict(X_scaled)
        y_pred = scaler_y.inverse_transform(y_scaled)

        return jsonify({"predicted_score": round(float(y_pred[0][0]), 2)})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# =========================
# Run server
# =========================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
