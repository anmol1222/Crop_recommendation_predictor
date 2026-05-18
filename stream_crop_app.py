import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import pickle
import streamlit as st

#load model
model=pickle.load(open("crop_recommendation.pkl",'rb'))

st.title("The Crop Recommendation System")
n=st.number_input("enter the Nitrogen Value")
p=st.number_input("Enter the Phosphorus Value")
k=st.number_input("Enter the Potassium Value")
temp=st.number_input("Enter Temperature")
humidity=st.number_input("Enter Humidity")
ph=st.number_input("Enter Ph value")
rainfall=st.number_input("Enter Rainfall")

if st.button("Predict"):
    with st.spinner("Predicting....."):
        features=np.array([[n,p,k,temp,humidity,ph,rainfall]])
        prediction=model.predict(features)[0]
    
    st.success(f"Predicted Label: {prediction}")    
    st.balloons()
    st.snow()