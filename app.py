import streamlit as st
import pandas as pd
import numpy as np
import pickle
import base64

# Function to create a download link for a DataFrame CSV file
def get_binary_file_downloader_html(df):
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="predictions.csv">Download Prediction CSV</a>'
    return href

st.title("Heart Disease Predictor")
tab1, tab2, tab3 = st.tabs(['Predict','Bulk Predict','Model Information'])

# ------------------ TAB 1: Single Prediction ------------------
with tab1:
    st.subheader("Enter patient details")

    # Input fields
    age = st.number_input("Age (years)", min_value=0, max_value=150)
    sex = st.selectbox("Sex", ["Male", "Female"])
    chest_pain = st.selectbox("Chest Pain type", ["Typical Angina","Atypical Angina","Non-Angina Pain","Asymptomatic"])
    resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", min_value=0, max_value=300)
    cholesterol = st.number_input("Serum Cholesterol (mm/dl)", min_value=0)
    fasting_bs = st.selectbox("Fasting blood sugar", ["<=120 mg/dl", "> 120 mg/dl"])
    resting_ecg = st.selectbox("Resting ECG Results", ["Normal","ST-T Wave Abnormality","Left Ventricular Hypertrophy"])
    max_hr = st.number_input("Maximum Heart Rate Achieved", min_value=60, max_value=202)
    exercise_angina = st.selectbox("Exercise-Induced Angina", ["Yes", "No"])
    oldpeak = st.number_input("Oldpeak (ST Depression)", min_value=0.0, max_value=10.0)
    st_slope = st.selectbox("Slope of Peak Exercise ST Segment", ["Upsloping", "Flat", "Downsloping"])

    # Convert categorical inputs to numeric
    sex = 0 if sex == "Male" else 1
    chest_pain = ["Typical Angina", "Atypical Angina", "Non-Angina Pain", "Asymptomatic"].index(chest_pain)
    fasting_bs = 1 if fasting_bs == "> 120 mg/dl" else 0
    resting_ecg = ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"].index(resting_ecg)
    exercise_angina = 1 if exercise_angina == "Yes" else 0
    st_slope = ["Upsloping", "Flat", "Downsloping"].index(st_slope)

    # Create DataFrame with correct column names
    input_data = pd.DataFrame({
        'Age': [age],
        'Sex': [sex],
        'ChestPainType': [chest_pain],
        'RestingBP': [resting_bp],
        'Cholesterol': [cholesterol],
        'FastingBS': [fasting_bs],
        'RestingECG': [resting_ecg],
        'MaxHR': [max_hr],
        'ExerciseAngina': [exercise_angina],
        'Oldpeak': [oldpeak],
        'ST_Slope': [st_slope],
    })

    # Models
    algonames = ['Decision Trees','Logistic Regression','Random Forest','Support Vector Machine']
    modelnames = ['Tree.pkl','LogisticR.pkl','RandomForest (1).pkl','SVM.pkl']

    # Predict function
    def predict_heart_disease(data):
        predictions = []
        for modelname in modelnames:
            model = pickle.load(open(modelname,'rb'))
            prediction = model.predict(data)
            predictions.append(prediction)
        return predictions

    # Submit button
    if st.button("Submit"):
        st.subheader('Results')
        st.markdown('----------------------------')
        result = predict_heart_disease(input_data)

        for i in range(len(result)):
            st.subheader(algonames[i])
            if result[i][0] == 0:
                st.write("No heart disease detected")
            else:
                st.write("Heart disease detected")
            st.markdown('-----------------------')

# ------------------ TAB 2: Bulk Prediction ------------------
with tab2:
    st.subheader("Upload CSV file for batch predictions")
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

    if uploaded_file is not None:
        input_data = pd.read_csv(uploaded_file)
        model = pickle.load(open('LogisticR.pkl','rb'))  # Using Logistic Regression as example

        # Expected columns
        expected_columns = ['Age','Sex','ChestPainType','RestingBP','Cholesterol','FastingBS',
                            'RestingECG','MaxHR','ExerciseAngina','Oldpeak','ST_Slope']

        if set(expected_columns).issubset(input_data.columns):
            # Predict using only the expected features
            input_data['Prediction LR'] = model.predict(input_data[expected_columns])

            st.subheader("Predictions:")
            st.write(input_data)

            # Download CSV
            st.markdown(get_binary_file_downloader_html(input_data), unsafe_allow_html=True)
        else:
            st.warning("Please make sure the uploaded CSV file has the correct columns: " + ", ".join(expected_columns))
    else:
        st.info("Upload a CSV file to get predictions")

# ------------------ TAB 3: Model Information ------------------
# ------------------ TAB 3: Model Information ------------------
with tab3:
    import plotly.express as px

    # Model accuracies
    Data = {
        'Decision Trees': 80.97,
        'Logistic Regression': 85.56,
        'Random Forest': 85.38,
        'Support Vector Machine': 85.86
    }

    Models = list(Data.keys())
    Accuracies = list(Data.values())

    # Create DataFrame
    df = pd.DataFrame({
        'Models': Models,
        'Accuracies': Accuracies
    })

    # Plot bar chart
    fig = px.bar(df, x='Models', y='Accuracies', text='Accuracies')
    fig.update_layout(yaxis_title='Accuracy (%)', xaxis_title='Model')
    st.plotly_chart(fig)
