import streamlit as st
import numpy as np
import pandas as pd
import joblib 

#load the trained model
model = joblib.load('logistic_regression_model.pkl')

#load the scaler
scaler = joblib.load('scaler.pkl')

#load the encoder
encoder = joblib.load('label_encoder_sex.pkl')

st.title('Titanic Survival Prediction')
st.write('Enter the details of the passenger to predict whether they survived or not')

#input fields for pasenger details
pclass = st.selectbox('Passenger Class (1 = 1st, 2 = 2nd, 3 = 3rd)',[1,2,3])
sex = st.selectbox('Sex',['male','female'])
age = st.number_input('Age',min_value=1,max_value=80, value=30)
sibsp = st.slider('Number of siblings/Spouses aboard', 0, 10, 0)
parch = st.slider('Number of parents/children aboard',0,10,0)
fare=st.slider('Fare',min_value=0.0,max_value=512.0,value=32.0)
embarked = st.selectbox('Port of embarkation',['C','Q','S'])

#sex encoding
sex = encoder.transform([sex])[0]

#embarked encoding
embarked_Q = 1 if embarked == 'Q' else 0
embarked_S = 1 if embarked == 'S' else 0

#prepare input data for prediction
input_data = np.array([[pclass,sex,age,sibsp,parch,fare,embarked_Q,embarked_S]])
input_data_scaled = scaler.transform(input_data)

#predict survival
if st.button('Predict Survival'):
    prediction = model.predict(input_data_scaled)
    if prediction[0] == 1:
        st.success('The passenger is predicted to have survived.')
    else:
        st.error('The passenger is predicted to have not survived.')
