import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(page_title="Used Car Price Prediction", layout="wide")

st.title("🚗 Used Car Price Prediction ")

# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("used_cars_data.csv")
    return df

df = load_data()

# -------------------------------------------------
# CLEAN DATA
# -------------------------------------------------
df = df.copy()

# Mileage: handle kmpl & km/kg
df["Mileage"] = (
    df["Mileage"]
    .str.replace(" kmpl", "", regex=False)
    .str.replace(" km/kg", "", regex=False)
)

df["Mileage"] = pd.to_numeric(df["Mileage"], errors="coerce")

# Engine
df["Engine"] = df["Engine"].str.replace(" CC", "", regex=False)
df["Engine"] = pd.to_numeric(df["Engine"], errors="coerce")

# Power
df["Power"] = df["Power"].str.replace(" bhp", "", regex=False)
df["Power"] = pd.to_numeric(df["Power"], errors="coerce")

# Drop unused columns
df.drop(columns=["S.No.", "Name", "New_Price"], inplace=True, errors="ignore")

# Drop missing values
df.dropna(inplace=True)

# -------------------------------------------------
# LOAD MODEL
# -------------------------------------------------
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    return model

model = load_model()

# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------
st.sidebar.title("Navigation")
section = st.sidebar.radio(
    "Go to",
    ["EDA Analysis", "Price Prediction"]
)

# =================================================
# 📊 EDA SECTION
# =================================================
if section == "EDA Analysis":

    st.header("📊 Exploratory Data Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Price Distribution")
        fig, ax = plt.subplots()
        sns.histplot(df["Price"], kde=True, ax=ax)
        ax.set_xlabel("Price (Lakhs)")
        st.pyplot(fig)

    with col2:
        st.subheader("Fuel Type Count")
        fig, ax = plt.subplots()
        sns.countplot(data=df, x="Fuel_Type", ax=ax)
        ax.set_xlabel("Fuel Type")
        ax.set_ylabel("Count")
        st.pyplot(fig)

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Transmission vs Price")
        fig, ax = plt.subplots()
        sns.boxplot(data=df, x="Transmission", y="Price", ax=ax)
        st.pyplot(fig)

    with col4:
        st.subheader("Owner Type vs Price")
        fig, ax = plt.subplots()
        sns.boxplot(data=df, x="Owner_Type", y="Price", ax=ax)
        st.pyplot(fig)

    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df.select_dtypes(include=np.number).corr(), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

# =================================================
# 🔮 PREDICTION SECTION
# =================================================
else:

    st.header("🔮 Used Car Price Prediction")

    col1, col2, col3 = st.columns(3)

    with col1:
        year = st.number_input("Year", min_value=1995, max_value=2025, value=2015)
        kms = st.number_input("Kilometers Driven", min_value=0, value=50000)
        mileage = st.number_input("Mileage", value=18.0)

    with col2:
        engine = st.number_input("Engine (CC)", value=1200)
        power = st.number_input("Power (bhp)", value=80)
        seats = st.number_input("Seats", min_value=2, max_value=10, value=5)

    with col3:
        fuel = st.selectbox("Fuel Type", df["Fuel_Type"].unique())
        transmission = st.selectbox("Transmission", df["Transmission"].unique())
        owner = st.selectbox("Owner Type", df["Owner_Type"].unique())
        location = st.selectbox("Location", df["Location"].unique())

    # Encode categorical variables
    input_df = pd.DataFrame({
        "Location": [location],
        "Year": [year],
        "Kilometers_Driven": [kms],
        "Fuel_Type": [fuel],
        "Transmission": [transmission],
        "Owner_Type": [owner],
        "Mileage": [mileage],
        "Engine": [engine],
        "Power": [power],
        "Seats": [seats]
    })

    input_encoded = pd.get_dummies(input_df)
    model_features = model.feature_names_in_
    input_encoded = input_encoded.reindex(columns=model_features, fill_value=0)

    if st.button("Predict Price 💰"):
        prediction = model.predict(input_encoded)[0]
        st.success(f"Estimated Car Price: ₹ {prediction:.2f} Lakhs")

# -------------------------------------------------
st.markdown("---")
st.markdown("✅ **Project: Used Cars Price Prediction with EDA & ML**")
