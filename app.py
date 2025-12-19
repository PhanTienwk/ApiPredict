from flask import Flask, request, jsonify
import pickle
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
import os
import traceback

app = Flask(__name__)

# =========================
# 1. Load model & scaler
# =========================
try:
    with open("scaler_X.pkl", "rb") as f:
        scaler_X = pickle.load(f)

    with open("scaler_y.pkl", "rb") as f:
        scaler_y = pickle.load(f)

    with open("category_maps.pkl", "rb") as f:
        category_maps = pickle.load(f)

    model = load_model("final_model_alo1.h5", compile=False)
    feature_order = scaler_X.feature_names_in_

    print("✅ Model và scaler load thành công")

except Exception as e:
    print("❌ Lỗi khi load model hoặc scaler:", e)
    traceback.print_exc()

# =========================
# 2. GET test server
# =========================
@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Server is running!"})

# =========================
# 3. POST predict với log chi tiết
# =========================
@app.route("/predict", methods=["POST"])
def predict():
    try:
        if not request.is_json:
            return jsonify({"error": "Request phải là JSON với Content-Type: application/json"}), 400

        input_data = request.get_json()
        print("📥 Dữ liệu nhận được:", input_data)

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
                value = str(df[col].iloc[0]).strip()
                if value not in mapping:
                    print(f"❌ Giá trị '{value}' chưa từng xuất hiện khi train ({col})")
                    return jsonify({"error": f"Giá trị '{value}' chưa từng xuất hiện khi train ({col})"}), 400
                df[col] = mapping[value]

        # Kiểm tra kiểu dữ liệu
        if any(df.dtypes == "object"):
            print("❌ Còn cột object chưa encode:", df.dtypes[df.dtypes == "object"].index.tolist())
            return jsonify({"error": "Còn cột object chưa encode"}), 400

        X_input = df[feature_order].values.astype(float)
        X_scaled = scaler_X.transform(X_input)
        y_scaled = model.predict(X_scaled)
        y_pred = scaler_y.inverse_transform(y_scaled)

        print("✅ Dự đoán thành công:", y_pred[0][0])

        return jsonify({"predicted_score": round(float(y_pred[0][0]), 2)})

    except Exception as e:
        print("❌ Lỗi khi predict:", e)
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# =========================
# 4. Run server trên Render
# =========================
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))  # Render yêu cầu dùng biến PORT
    app.run(host="0.0.0.0", port=port)
