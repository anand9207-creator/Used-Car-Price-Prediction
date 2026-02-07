import pandas as pd
import pickle
import re
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# --------------------------------------------------
# Load dataset
# --------------------------------------------------
df = pd.read_csv("used_cars_data.csv")

print("Columns:", df.columns)

# --------------------------------------------------
# Select required columns
# --------------------------------------------------
df = df[[
    "Year",
    "Kilometers_Driven",
    "Fuel_Type",
    "Transmission",
    "Mileage",
    "Engine",
    "Power",
    "Seats",
    "Price"
]]

# --------------------------------------------------
# Drop missing values
# --------------------------------------------------
df = df.dropna()

# --------------------------------------------------
# CLEAN NUMERIC COLUMNS (VERY IMPORTANT)
# --------------------------------------------------

# Mileage: handles kmpl, km/kg, etc.
df["Mileage"] = df["Mileage"].astype(str).str.extract(r"([\d\.]+)").astype(float)

# Engine: "1197 CC"
df["Engine"] = df["Engine"].astype(str).str.extract(r"([\d\.]+)").astype(float)

# Power: "74 bhp"
df["Power"] = df["Power"].astype(str).str.extract(r"([\d\.]+)").astype(float)

# --------------------------------------------------
# Encode categorical columns
# --------------------------------------------------
df["Fuel_Type"] = df["Fuel_Type"].map({
    "Petrol": 0,
    "Diesel": 1,
    "CNG": 2,
    "Electric": 3,
    "LPG": 4
})

df["Transmission"] = df["Transmission"].map({
    "Manual": 0,
    "Automatic": 1
})

# Drop rows created as NaN after mapping
df = df.dropna()

# --------------------------------------------------
# Features & target
# --------------------------------------------------
X = df.drop("Price", axis=1)
y = df["Price"]

# --------------------------------------------------
# Train-test split
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------------------------------------------------
# Train model
# --------------------------------------------------
model = RandomForestRegressor(
    n_estimators=300,
    random_state=42
)

model.fit(X_train, y_train)

# --------------------------------------------------
# Save model
# --------------------------------------------------
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ model.pkl created successfully without errors")
