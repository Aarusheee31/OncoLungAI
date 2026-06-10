import streamlit as st
import pandas as pd
import joblib


st.set_page_config(
    page_title="OncoLungAI",
    page_icon="🫁",
    layout="wide"
)


model = joblib.load("oncolung_model.pkl")


st.title("🫁 OncoLungAI")
st.subheader("AI-Powered Lung Cancer Risk Assessment")

st.markdown("""
Assess lung cancer risk using patient symptoms,
lifestyle factors, and machine learning.
""")


col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Accuracy", "91.9%")

with col2:
    st.metric("Precision", "96%")

with col3:
    st.metric("Recall", "94%")

st.divider()



st.header("📋 Patient Information")

left, right = st.columns(2)

with left:

    gender = st.selectbox(
        "👤 Gender",
        ["Female", "Male"]
    )

    age = st.slider(
        "🎂 Age",
        20,
        90,
        50
    )

    smoking = st.selectbox(
        "🚬 Smoking",
        ["No", "Yes"]
    )

    yellow_fingers = st.selectbox(
        "🟡 Yellow Fingers",
        ["No", "Yes"]
    )

    anxiety = st.selectbox(
        "😟 Anxiety",
        ["No", "Yes"]
    )

    peer_pressure = st.selectbox(
        "👥 Peer Pressure",
        ["No", "Yes"]
    )

    chronic_disease = st.selectbox(
        "🩺 Chronic Disease",
        ["No", "Yes"]
    )

with right:

    fatigue = st.selectbox(
        "😴 Fatigue",
        ["No", "Yes"]
    )

    allergy = st.selectbox(
        "🤧 Allergy",
        ["No", "Yes"]
    )

    wheezing = st.selectbox(
        "🫁 Wheezing",
        ["No", "Yes"]
    )

    alcohol = st.selectbox(
        "🍷 Alcohol Consumption",
        ["No", "Yes"]
    )

    coughing = st.selectbox(
        "😷 Coughing",
        ["No", "Yes"]
    )

    shortness_breath = st.selectbox(
        "💨 Shortness of Breath",
        ["No", "Yes"]
    )

    swallowing = st.selectbox(
        "🥤 Swallowing Difficulty",
        ["No", "Yes"]
    )

    chest_pain = st.selectbox(
        "❤️ Chest Pain",
        ["No", "Yes"]
    )



def yes_no_to_model(value):
    return 2 if value == "Yes" else 1


gender_value = 1 if gender == "Male" else 0


if st.button("🔍 Assess Risk", use_container_width=True):

    patient_data = pd.DataFrame([{
        "GENDER": gender_value,
        "AGE": age,
        "SMOKING": yes_no_to_model(smoking),
        "YELLOW_FINGERS": yes_no_to_model(yellow_fingers),
        "ANXIETY": yes_no_to_model(anxiety),
        "PEER_PRESSURE": yes_no_to_model(peer_pressure),
        "CHRONIC DISEASE": yes_no_to_model(chronic_disease),
        "FATIGUE ": yes_no_to_model(fatigue),
        "ALLERGY ": yes_no_to_model(allergy),
        "WHEEZING": yes_no_to_model(wheezing),
        "ALCOHOL CONSUMING": yes_no_to_model(alcohol),
        "COUGHING": yes_no_to_model(coughing),
        "SHORTNESS OF BREATH": yes_no_to_model(shortness_breath),
        "SWALLOWING DIFFICULTY": yes_no_to_model(swallowing),
        "CHEST PAIN": yes_no_to_model(chest_pain)
    }])

    prediction = model.predict(patient_data)[0]
    probability = model.predict_proba(patient_data)[0][1]

    st.divider()

    st.header("📊 Assessment Result")

    if probability >= 0.75:

        st.error(
            f"🔴 High Risk Detected\n\nEstimated Risk: {probability:.1%}"
        )

        st.markdown("""
### Recommendation

Please consult a healthcare professional for further evaluation.
This model is intended for educational and screening purposes only.
""")

    elif probability >= 0.40:

        st.warning(
            f"🟡 Moderate Risk Detected\n\nEstimated Risk: {probability:.1%}"
        )

    else:

        st.success(
            f"🟢 Low Risk Detected\n\nEstimated Risk: {probability:.1%}"
        )

    st.progress(float(probability))

    st.info(
        "⚠️ This tool is not a substitute for professional medical advice."
    )