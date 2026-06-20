import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
)

# -----------------------------
# CSS
# -----------------------------
st.markdown("""
<style>

/* Main App */
.stApp{
    background-color: white !important;
    color: black !important;
}

/* Headings */
h1, h2, h3, h4, h5, h6{
    color: black !important;
}

/* Normal text */
p, span, div, label{
    color: black !important;
}

/* Sidebar */
section[data-testid="stSidebar"]{
    background-color: #F5F5F5;
}

section[data-testid="stSidebar"] *{
    color: black !important;
}

/* Form */
div[data-testid="stForm"]{
    background: white;
    padding:25px;
    border-radius:10px;
    border:1px solid #E5E7EB;
}

/* Text Input */
.stTextInput input{
    background:white !important;
    color:black !important;
}

/* Number Input */
.stNumberInput input{
    background:white !important;
    color:black !important;
}

/* Select Box */
.stSelectbox div{
    color:black !important;
}

/* Multiselect */
.stMultiSelect div{
    color:black !important;
}

/* Text Area */
.stTextArea textarea{
    color:black !important;
    background:white !important;
}

/* Buttons */
.stButton>button{
    background:#2563EB !important;
    color:white !important;
    border-radius:8px;
    border:none;
}

.stButton>button:hover{
    background:#1D4ED8 !important;
    color:white !important;
}

/* Metric */
[data-testid="stMetric"]{
    color:black !important;
}

[data-testid="stMetric"] *{
    color:black !important;
}

/* Tables */
table{
    color:black !important;
}

/* Markdown */
.stMarkdown{
    color:black !important;
}

/* Success, Warning, Error text */
.stAlert{
    color:black !important;
}

/* Radio */
.stRadio label{
    color:black !important;
}

/* Checkbox */
.stCheckbox label{
    color:black !important;
}

/* Slider */
.stSlider label{
    color:black !important;
}

/* Expander */
details{
    color:black !important;
}

/* Progress text */
.stProgress{
    color:black !important;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# Load Model
# -----------------------------
model = joblib.load("models/tuned_models/RandomForestClassifier.pkl")

# -----------------------------
# Sidebar
# -----------------------------

st.sidebar.title("📊 Customer Churn Predictor")

st.sidebar.info("""
**Model**

Random Forest (Tuned)

---

Dataset

IBM Telco Customer Churn

---

Purpose

Predict customers likely to churn.
""")

# -----------------------------
# Title
# -----------------------------

st.title("📡 Customer Churn Prediction Dashboard")

st.write(
    "Predict whether a telecom customer is likely to churn using the trained Machine Learning model."
)

# -----------------------------
# Form
# -----------------------------

with st.form("prediction_form"):

    st.subheader("👤 Customer Information")

    c1,c2,c3 = st.columns(3)

    with c1:
        gender = st.selectbox("Gender",["Male","Female"])

        senior = st.selectbox(
            "Senior Citizen",
            [0,1]
        )

        partner = st.selectbox(
            "Partner",
            ["Yes","No"]
        )

        dependents = st.selectbox(
            "Dependents",
            ["Yes","No"]
        )

    with c2:

        tenure = st.number_input(
            "Tenure",
            min_value=0,
            max_value=100
        )

        tenure_group = st.selectbox(
            "Tenure Group",
            ["0-1yr","1-2yr","2-4yr","4+yr"]
        )

        contract = st.selectbox(
            "Contract",
            [
                "Month-to-month",
                "One year",
                "Two year"
            ]
        )

    with c3:

        monthly = st.number_input(
            "Monthly Charges",
            min_value=0.0
        )

        total = st.number_input(
            "Total Charges",
            min_value=0.0
        )

    st.divider()

    st.subheader("📞 Services")

    c4,c5,c6 = st.columns(3)

    with c4:

        phone = st.selectbox(
            "Phone Service",
            ["Yes","No"]
        )

        multiple = st.selectbox(
            "Multiple Lines",
            ["Yes","No","No phone service"]
        )

        internet = st.selectbox(
            "Internet Service",
            ["DSL","Fiber optic","No"]
        )

    with c5:

        security = st.selectbox(
            "Online Security",
            ["Yes","No","No internet service"]
        )

        backup = st.selectbox(
            "Online Backup",
            ["Yes","No","No internet service"]
        )

        protection = st.selectbox(
            "Device Protection",
            ["Yes","No","No internet service"]
        )

    with c6:

        tech = st.selectbox(
            "Tech Support",
            ["Yes","No","No internet service"]
        )

        tv = st.selectbox(
            "Streaming TV",
            ["Yes","No","No internet service"]
        )

        movies = st.selectbox(
            "Streaming Movies",
            ["Yes","No","No internet service"]
        )

    st.divider()

    st.subheader("💳 Billing")

    c7,c8 = st.columns(2)

    with c7:

        paperless = st.selectbox(
            "Paperless Billing",
            ["Yes","No"]
        )

    with c8:

        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    submit = st.form_submit_button("Predict Customer Churn")

# -----------------------------
# Prediction
# -----------------------------
# -----------------------------
# Feature Engineering
# -----------------------------

total_services = sum([
    phone == "Yes",
    multiple == "Yes",
    internet != "No",
    security == "Yes",
    backup == "Yes",
    protection == "Yes",
    tech == "Yes",
    tv == "Yes",
    movies == "Yes"
])

average_charges = total / tenure if tenure > 0 else 0
if submit:

    input_df = pd.DataFrame({

    "gender":[gender],
    "SeniorCitizen":[str(senior)],
    "Partner":[partner],
    "Dependents":[dependents],
    "tenure":[tenure],
    "PhoneService":[phone],
    "MultipleLines":[multiple],
    "InternetService":[internet],
    "OnlineSecurity":[security],
    "OnlineBackup":[backup],
    "DeviceProtection":[protection],
    "TechSupport":[tech],
    "StreamingTV":[tv],
    "StreamingMovies":[movies],
    "Contract":[contract],
    "PaperlessBilling":[paperless],
    "PaymentMethod":[payment],
    "MonthlyCharges":[monthly],
    "TotalCharges":[total],
    "tenure_group":[tenure_group],

    # Engineered Features
    "TotalServices":[total_services],
    "AverageCharges":[average_charges]

})

    prediction = model.predict(input_df)[0]

    probability = model.predict_proba(input_df)[0][1]

    st.divider()

    st.subheader("📈 Prediction Result")

    if prediction == 1:

        st.error("🔴 Customer is likely to Churn")

    else:

        st.success("🟢 Customer is likely to Stay")

    st.progress(float(probability))

    st.metric(
        "Churn Probability",
        f"{probability*100:.2f}%"
    )

    st.subheader("💡 Recommendation")

    if prediction == 1:

        st.warning("""

✔ Contact customer immediately

✔ Offer loyalty discount

✔ Recommend long-term contract

✔ Assign retention executive

""")

    else:

        st.success("""

✔ Continue regular engagement

✔ Recommend premium plans

✔ Maintain customer satisfaction

""")