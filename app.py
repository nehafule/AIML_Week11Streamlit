
import streamlit as st
import pandas as pd
import joblib

from sklearn.datasets import load_breast_cancer

# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🏥",
    layout="wide"
)

# --------------------------------
# 2. Load Saved Model
# --------------------------------

saved_data = joblib.load("breast_cancer_model.pkl")

model = saved_data["model"]
feature_names = saved_data["feature_names"]
target_names = saved_data["target_names"]

# --------------------------------
# 3. Initialize Session History
# --------------------------------

if "history" not in st.session_state:
    st.session_state.history = []

# --------------------------------
# 4. Application Title
# --------------------------------

st.title("🏥 Breast Cancer Prediction System")

st.write(
    "Machine Learning Web Application "
    "using Logistic Regression."
)

st.info(
    "Enter the measurements and click the Predict button."
)

# --------------------------------
# 5. Sidebar Information
# --------------------------------

st.sidebar.title("Model Information")

st.sidebar.write("Algorithm: Logistic Regression")
st.sidebar.write("Dataset: Breast Cancer Wisconsin")
st.sidebar.write("Features: 30")
st.sidebar.write("Library: Scikit-learn")
st.sidebar.write("Deployment: Streamlit")

# --------------------------------
# 6. Load Sample Dataset
# --------------------------------

data = load_breast_cancer()

sample_values = data.data[0]

# --------------------------------
# 7. User Input Fields
# --------------------------------

st.header("Enter Patient Measurements")

input_values = []

col1, col2 = st.columns(2)

for i, feature in enumerate(feature_names):

    with col1 if i % 2 == 0 else col2:

        value = st.number_input(
            feature,
            min_value=0.0,
            value=float(sample_values[i]),
            format="%.4f",
            key=f"feature_{i}"
        )

        input_values.append(value)

# --------------------------------
# 8. Prediction Button
# --------------------------------

st.divider()

if st.button("Predict", type="primary"):

    input_df = pd.DataFrame(
        [input_values],
        columns=feature_names
    )

    # Make Prediction
    prediction = model.predict(input_df)[0]

    # Prediction Probability
    probabilities = model.predict_proba(input_df)[0]

    # Display Result
    st.subheader("Prediction Result")

    st.write(
        "Predicted Class:",
        target_names[prediction]
    )

    if prediction == 0:

        st.error("Prediction: Malignant")

    else:

        st.success("Prediction: Benign")

    # Display Probabilities
    malignant_probability = probabilities[0] * 100
    benign_probability = probabilities[1] * 100

    st.write(
        "Malignant Probability:",
        round(malignant_probability, 2),
        "%"
    )

    st.write(
        "Benign Probability:",
        round(benign_probability, 2),
        "%"
    )

    # Probability Chart
    chart_data = pd.DataFrame(
        {
            "Probability (%)": [
                malignant_probability,
                benign_probability
            ]
        },
        index=["Malignant", "Benign"]
    )

    st.subheader("Prediction Probability Chart")

    st.bar_chart(chart_data)

    # --------------------------------
    # 9. Save Prediction History
    # --------------------------------

    st.session_state.history.append(
        {
            "Prediction": target_names[prediction],
            "Malignant Probability": round(
                malignant_probability, 2
            ),
            "Benign Probability": round(
                benign_probability, 2
            )
        }
    )

    st.success("Prediction saved in history!")

    st.warning(
        "Educational demonstration only. "
        "This application is not a medical diagnosis tool."
    )

# --------------------------------
# 10. Prediction History
# --------------------------------

st.divider()

st.header("📊 Prediction History")

if st.session_state.history:

    history_df = pd.DataFrame(
        st.session_state.history
    )

    st.dataframe(
        history_df,
        use_container_width=True
    )

    # Download CSV
    csv = history_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download Prediction History (CSV)",
        data=csv,
        file_name="prediction_history.csv",
        mime="text/csv"
    )

    # Clear History
    if st.button("Clear History"):

        st.session_state.history = []

        st.rerun()

else:

    st.info("No prediction history available yet.")

# --------------------------------
# 11. Footer
# --------------------------------

st.divider()

st.caption(
    "AI/ML Internship - Week 11 | "
    "Model Deployment using Streamlit"
)

st.caption("Developed by: Neha Somnath Fule")
