from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("student_result_model.pkl")
scaler = joblib.load("scaler.pkl")

@app.route("/")
def home():
    return "Student Result Prediction API Running"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    studytime = data["studytime"]
    failures = data["failures"]
    absences = data["absences"]
    G1 = data["G1"]
    G2 = data["G2"]

    input_data = np.array([[studytime, failures, absences, G1, G2]])
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    result = "PASS" if prediction[0] == 1 else "FAIL"

    return jsonify({"Result": result})

if __name__ == "__main__":
    app.run(debug=True)
