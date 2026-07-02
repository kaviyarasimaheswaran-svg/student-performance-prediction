import streamlit as st
import pandas as pd
import pickle

with open("model.pkl", "rb") as file:
    model = pickle.load(file)

with open("label_encoders.pkl", "rb") as file:
    encoders = pickle.load(file)

st.set_page_config(page_title="Student Performance Prediction", page_icon="🎓")

st.title("🎓 Student Performance Prediction")
st.write("Predict whether a student will PASS or FAIL in Mathematics using a Decision Tree model.")

gender = st.selectbox("Gender", encoders["gender"].classes_)
race = st.selectbox("Race/Ethnicity", encoders["race/ethnicity"].classes_)
parent = st.selectbox(
    "Parental Level of Education",
    encoders["parental level of education"].classes_
)
lunch = st.selectbox("Lunch", encoders["lunch"].classes_)
test = st.selectbox(
    "Test Preparation Course",
    encoders["test preparation course"].classes_
)

reading = st.slider("Reading Score", 0, 100, 50)
writing = st.slider("Writing Score", 0, 100, 50)

if st.button("Predict"):

    input_data = pd.DataFrame({
        "gender":[encoders["gender"].transform([gender])[0]],
        "race/ethnicity":[encoders["race/ethnicity"].transform([race])[0]],
        "parental level of education":[encoders["parental level of education"].transform([parent])[0]],
        "lunch":[encoders["lunch"].transform([lunch])[0]],
        "test preparation course":[encoders["test preparation course"].transform([test])[0]],
        "reading score":[reading],
        "writing score":[writing]
    })

    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.success("✅ Prediction: PASS")
    else:
        st.error("❌ Prediction: FAIL")