import joblib
import numpy as np
import streamlit as st

st.set_page_config(page_title="Employee Churn Predictor", page_icon="📊")
st.title("Employee Churn Prediction App")
st.write("Predict whether an employee is likely to stay or leave using a trained MLP model.")

artifact = joblib.load("churn_model.pkl")
model = artifact["model"]
dept_classes = artifact["dept_classes"]
salary_classes = artifact["salary_classes"]

satisfaction = st.slider("Satisfaction Level (0–1)", 0.0, 1.0, 0.5, 0.01)
evaluation = st.slider("Last Evaluation Score (0–1)", 0.0, 1.0, 0.7, 0.01)
projects = st.number_input("Number of Projects", min_value=1, max_value=10, value=4)
hours = st.number_input("Average Monthly Hours", min_value=80, max_value=350, value=200)
tenure = st.number_input("Years at Company", min_value=1, max_value=15, value=3)
accident = st.selectbox("Work Accident", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
promotion = st.selectbox("Promotion in Last 5 Years", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
dept = st.selectbox("Department", dept_classes)
salary = st.selectbox("Salary Level", salary_classes)

if st.button("Predict Churn"):
    dept_encoded = dept_classes.index(dept)
    salary_encoded = salary_classes.index(salary)
    X_new = np.array([[satisfaction, evaluation, projects, hours, tenure, accident, promotion, dept_encoded, salary_encoded]])
    pred = model.predict(X_new)[0]
    prob_leave = model.predict_proba(X_new)[0][1]

    if pred == 1:
        st.error(f"Prediction: Likely to **LEAVE** (P(leave) = {prob_leave * 100:.1f}%)")
    else:
        st.success(f"Prediction: Likely to **STAY** (P(leave) = {prob_leave * 100:.1f}%)")