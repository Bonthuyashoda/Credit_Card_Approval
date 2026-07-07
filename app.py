from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# ===========================
# Load Model
# ===========================

model = pickle.load(open("best_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
feature_columns = pickle.load(open("feature_columns.pkl", "rb"))

# ===========================
# Home Page
# ===========================

@app.route("/")
def home():
    return render_template("index.html")


# ===========================
# Prediction
# ===========================

@app.route("/predict", methods=["POST"])
def predict():

    # Create all features with default value 0
    data = {col: 0 for col in feature_columns}

    # -------------------------
    # Numerical Features
    # -------------------------

    data["CODE_GENDER"] = int(request.form["gender"])
    data["FLAG_OWN_CAR"] = int(request.form["car"])
    data["FLAG_OWN_REALTY"] = int(request.form["realty"])

    data["CNT_CHILDREN"] = int(request.form["children"])
    data["AMT_INCOME_TOTAL"] = float(request.form["income"])

    data["CNT_FAM_MEMBERS"] = float(request.form["family"])

    data["AGE"] = int(request.form["age"])

    data["YEARS_EMPLOYED"] = float(request.form["employment"])

    data["FLAG_MOBIL"] = 1
    data["FLAG_WORK_PHONE"] = 0
    data["FLAG_PHONE"] = 0
    data["FLAG_EMAIL"] = 0

    # -------------------------
    # Income Type
    # -------------------------

    income = request.form["income_type"]

    if income == "Working":
        data["NAME_INCOME_TYPE_Working"] = 1

    elif income == "Pensioner":
        data["NAME_INCOME_TYPE_Pensioner"] = 1

    elif income == "State servant":
        data["NAME_INCOME_TYPE_State servant"] = 1

    elif income == "Student":
        data["NAME_INCOME_TYPE_Student"] = 1

    # Commercial associate
    # All remain 0

    # -------------------------
    # Education
    # -------------------------

    education = request.form["education"]

    if education == "Higher education":
        data["NAME_EDUCATION_TYPE_Higher education"] = 1

    elif education == "Incomplete higher":
        data["NAME_EDUCATION_TYPE_Incomplete higher"] = 1

    elif education == "Lower secondary":
        data["NAME_EDUCATION_TYPE_Lower secondary"] = 1

    elif education == "Secondary / secondary special":
        data["NAME_EDUCATION_TYPE_Secondary / secondary special"] = 1

    # Academic degree
    # All remain 0

    # -------------------------
    # Family Status
    # -------------------------

    family_status = request.form["family_status"]

    if family_status == "Married":
        data["NAME_FAMILY_STATUS_Married"] = 1

    elif family_status == "Separated":
        data["NAME_FAMILY_STATUS_Separated"] = 1

    elif family_status == "Single / not married":
        data["NAME_FAMILY_STATUS_Single / not married"] = 1

    elif family_status == "Widow":
        data["NAME_FAMILY_STATUS_Widow"] = 1

    # Civil marriage
    # All remain 0

    # -------------------------
    # Housing Type
    # -------------------------

    housing = request.form["housing"]

    if housing == "House / apartment":
        data["NAME_HOUSING_TYPE_House / apartment"] = 1

    elif housing == "Municipal apartment":
        data["NAME_HOUSING_TYPE_Municipal apartment"] = 1

    elif housing == "Office apartment":
        data["NAME_HOUSING_TYPE_Office apartment"] = 1

    elif housing == "Rented apartment":
        data["NAME_HOUSING_TYPE_Rented apartment"] = 1

    elif housing == "With parents":
        data["NAME_HOUSING_TYPE_With parents"] = 1

    # Co-op apartment
    # All remain 0
        # -------------------------
    # Occupation
    # -------------------------

    occupation = request.form["occupation"]

    if occupation == "Cleaning staff":
        data["OCCUPATION_TYPE_Cleaning staff"] = 1

    elif occupation == "Cooking staff":
        data["OCCUPATION_TYPE_Cooking staff"] = 1

    elif occupation == "Core staff":
        data["OCCUPATION_TYPE_Core staff"] = 1

    elif occupation == "Drivers":
        data["OCCUPATION_TYPE_Drivers"] = 1

    elif occupation == "HR staff":
        data["OCCUPATION_TYPE_HR staff"] = 1

    elif occupation == "High skill tech staff":
        data["OCCUPATION_TYPE_High skill tech staff"] = 1

    elif occupation == "IT staff":
        data["OCCUPATION_TYPE_IT staff"] = 1

    elif occupation == "Laborers":
        data["OCCUPATION_TYPE_Laborers"] = 1

    elif occupation == "Low-skill Laborers":
        data["OCCUPATION_TYPE_Low-skill Laborers"] = 1

    elif occupation == "Managers":
        data["OCCUPATION_TYPE_Managers"] = 1

    elif occupation == "Medicine staff":
        data["OCCUPATION_TYPE_Medicine staff"] = 1

    elif occupation == "Private service staff":
        data["OCCUPATION_TYPE_Private service staff"] = 1

    elif occupation == "Realty agents":
        data["OCCUPATION_TYPE_Realty agents"] = 1

    elif occupation == "Sales staff":
        data["OCCUPATION_TYPE_Sales staff"] = 1

    elif occupation == "Secretaries":
        data["OCCUPATION_TYPE_Secretaries"] = 1

    elif occupation == "Security staff":
        data["OCCUPATION_TYPE_Security staff"] = 1

    elif occupation == "Unknown":
        data["OCCUPATION_TYPE_Unknown"] = 1

    elif occupation == "Waiters/barmen staff":
        data["OCCUPATION_TYPE_Waiters/barmen staff"] = 1

    # Accountants
    # Base category (all occupation columns remain 0)

    # -------------------------
    # Create DataFrame
    # -------------------------

    input_df = pd.DataFrame([data])

    # Keep exact feature order
    input_df = input_df[feature_columns]

    # -------------------------
    # Scale Input
    # -------------------------

    input_scaled = scaler.transform(input_df)

    # -------------------------
    # Prediction
    # -------------------------

    prediction = model.predict(input_scaled)[0]

    if prediction == 1:
        result = "Credit Card Approved"
    else:
        result = "Credit Card Rejected"

    return render_template(
        "result.html",
        prediction=result
    )


# ===========================
# Run Flask
# ===========================

if __name__ == "__main__":
    app.run(debug=True)