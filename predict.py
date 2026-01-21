# predict.py
import joblib
import numpy as np

model = joblib.load("student_result_model.pkl")
scaler = joblib.load("scaler.pkl")

# new_student = np.array([[2, 0, 5, 12, 13]])  # Example: studytime=2, failures=0, absences=5, G1=12, G2=13
new_student = np.array([[1, 3, 20, 7, 6]])    # Example: studytime=1, failures=3, absences=20, G1=7, G2=6

new_student_scaled = scaler.transform(new_student)

prediction = model.predict(new_student_scaled)

if prediction[0] == 1:
    print("Student will PASS ✅")
else:
    print("Student will FAIL ❌")
