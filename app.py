import streamlit as st
import numpy as np
import joblib
import os
from groq import Groq

client=Groq(api_key=os.getenv("GROQ_API_KEY"))

model=joblib.load("student_performance_model.pkl")
sc=joblib.load("scaler.pkl")
st.set_page_config(page_title="Student Performance Predictor",page_icon="🎓",layout="centered")
st.title("Student performance prediction model")
st.write("Enter the student  details to predict the final G3 marks.")
col1,col2=st.columns(2)
with col1:
    school=st.number_input("School")  
    sex=st.number_input("Sex")
    age=st.number_input("Age")
    address=st.number_input("Address")
    famsize=st.number_input("Family Size")
    Pstatus=st.number_input("Parent status")
    Medu=st.number_input("Mother Edu")
    Fedu=st.number_input("Father Edu")
    Mjob=st.number_input("Mother job")
    Fjob=st.number_input("Father job")
    reason=st.number_input("Reason")
    guardian=st.number_input("Guardian")
    traveltime=st.number_input("Traveltime")
    studytime=st.number_input("Studytime")
    failures=st.number_input("Failures")
    schoolsup=st.number_input("School Education support")
with col2:
    famsup=st.number_input("Family Education Support")
    paid=st.number_input("Paid")
    activities=st.number_input("Activities")
    nursery=st.number_input("Nursery")
    higher=st.number_input("Higher")
    internet=st.number_input("Internet")
    romantic=st.number_input("Romantic")
    famrel=st.number_input("Quality of Family Relationship")
    freetime=st.number_input("Freetime")
    goout=st.number_input("Goout")
    Dalc=st.number_input("Workday Alcohol Consumption")
    Walc=st.number_input("Weekend Alcohol Consumption")
    health=st.number_input("Health")
    absences=st.number_input("Absences")
    G1=st.number_input("G1")
    G2=st.number_input("G2") 
    
if st.button("🔎 Predict",use_container_width=True):
    data=np.array([[school, sex, age, address, famsize, Pstatus, Medu, Fedu,
       Mjob, Fjob, reason, guardian, traveltime, studytime,
       failures, schoolsup, famsup, paid, activities, nursery,
       higher, internet, romantic, famrel, freetime, goout, Dalc,
       Walc, health,absences, G1,G2]])
    
    #data=sc.transform(data)
    prediction=model.predict(data)

    st.write(" 🎯Predicted G3 Marks are : ",prediction[0])

    prompt=f"""
    The students predicted final marks are {prediction[0]/20} out of 20
    Provide:
    1.Classify Performance as Excellent(16-20),good(13-20),average(10-12),needs improvement(0-9)
    2.Five study suggestions
    3.one motivational quote
    
    keep the response under 150 words."""
    response=client.chat.completions.create(
       model="llama-3.3-70b-versatile",
    messages=[
        {"role": "user", "content": prompt}

      ]
    )
    st.subheader("🤖AI Study Advisor")
    st.write(response.choices[0].message.content)

st.divider()
st.markdown("___")
st.caption("Created by Shivansh Mishra")