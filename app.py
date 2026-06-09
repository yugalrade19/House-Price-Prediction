import streamlit as st
import numpy as np
import pandas as pd
import joblib
 
# Load model, scaler and feature columns
model           = joblib.load("house_price_model.pkl")
scaler          = joblib.load("scaler.pkl")
feature_columns = joblib.load("feature_columns.pkl")
 
# App Title
st.title("🏡 House Price Prediction")
st.write("Enter house details below to predict the sale price.")
 
# ── SECTION 1: Basic Info ──────────────────────────────────────
st.subheader("📋 Basic Information")
col1, col2, col3 = st.columns(3)
with col1:
    OverallQual = st.slider("Overall Quality (1-10)", 1, 10, 5)
with col2:
    OverallCond = st.slider("Overall Condition (1-10)", 1, 10, 5)
with col3:
    YearBuilt = st.number_input("Year Built", min_value=1800, max_value=2025, value=2000)
 
col4, col5 = st.columns(2)
with col4:
    YearRemodAdd = st.number_input("Year Remodeled", min_value=1800, max_value=2025, value=2000)
with col5:
    Neighborhood = st.selectbox("Neighborhood", [
        'CollgCr','Veenker','Crawfor','NoRidge','Mitchel','Somerst',
        'NWAmes','OldTown','BrkSide','Sawyer','NridgHt','NAmes',
        'SawyerW','IDOTRR','MeadowV','Edwards','Timber','Gilbert',
        'StoneBr','ClearCr','NPkVill','Blmngtn','BrDale','SWISU','Blueste'
    ])
 
# ── SECTION 2: Area & Rooms ────────────────────────────────────
st.subheader("📐 Area & Rooms")
col6, col7, col8 = st.columns(3)
with col6:
    GrLivArea = st.number_input("Above Ground Living Area (sqft)", min_value=100, max_value=10000, value=1500)
with col7:
    TotalBsmtSF = st.number_input("Total Basement Area (sqft)", min_value=0, max_value=6000, value=800)
with col8:
    GarageArea = st.number_input("Garage Area (sqft)", min_value=0, max_value=2000, value=400)
 
col9, col10, col11 = st.columns(3)
with col9:
    BedroomAbvGr = st.number_input("Bedrooms Above Ground", min_value=0, max_value=10, value=3)
with col10:
    FullBath = st.number_input("Full Bathrooms", min_value=0, max_value=5, value=2)
with col11:
    HalfBath = st.number_input("Half Bathrooms", min_value=0, max_value=5, value=0)
 
col12, col13 = st.columns(2)
with col12:
    TotRmsAbvGrd = st.number_input("Total Rooms Above Ground", min_value=1, max_value=20, value=7)
with col13:
    GarageCars = st.number_input("Garage Car Capacity", min_value=0, max_value=5, value=2)
 
# ── SECTION 3: Quality Features ───────────────────────────────
st.subheader("⭐ Quality Features")
quality_map = {"Excellent (Ex)": 5, "Good (Gd)": 4, "Average (TA)": 3, "Fair (Fa)": 2, "Poor (Po)": 1, "None": 0}
 
col14, col15 = st.columns(2)
with col14:
    KitchenQual = st.selectbox("Kitchen Quality", list(quality_map.keys()), index=2)
with col15:
    ExterQual = st.selectbox("Exterior Quality", list(quality_map.keys()), index=2)
 
col16, col17 = st.columns(2)
with col16:
    BsmtQual = st.selectbox("Basement Quality", list(quality_map.keys()), index=2)
with col17:
    FireplaceQu = st.selectbox("Fireplace Quality", list(quality_map.keys()), index=5)
 
# ── SECTION 4: Other Features ─────────────────────────────────
st.subheader("🏠 Other Features")
col18, col19 = st.columns(2)
with col18:
    CentralAir = st.selectbox("Central Air Conditioning", ["Y", "N"])
with col19:
    LotArea = st.number_input("Lot Area (sqft)", min_value=100, max_value=100000, value=8000)
 
col20, col21 = st.columns(2)
with col20:
    Fireplaces = st.number_input("Number of Fireplaces", min_value=0, max_value=5, value=0)
with col21:
    MoSold = st.number_input("Month Sold", min_value=1, max_value=12, value=6)
 
# ── PREDICT ───────────────────────────────────────────────────
if st.button("🔍 Predict House Price"):
 
    # Build input dictionary with all features set to 0 first
    input_dict = {col: 0 for col in feature_columns}
 
    # Fill known inputs
    input_dict["OverallQual"]   = OverallQual
    input_dict["OverallCond"]   = OverallCond
    input_dict["YearBuilt"]     = YearBuilt
    input_dict["YearRemodAdd"]  = YearRemodAdd
    input_dict["GrLivArea"]     = GrLivArea
    input_dict["TotalBsmtSF"]   = TotalBsmtSF
    input_dict["GarageArea"]    = GarageArea
    input_dict["BedroomAbvGr"]  = BedroomAbvGr
    input_dict["FullBath"]      = FullBath
    input_dict["HalfBath"]      = HalfBath
    input_dict["TotRmsAbvGrd"]  = TotRmsAbvGrd
    input_dict["GarageCars"]    = GarageCars
    input_dict["Fireplaces"]    = Fireplaces
    input_dict["LotArea"]       = LotArea
    input_dict["MoSold"]        = MoSold
    input_dict["CentralAir"]    = 1 if CentralAir == "Y" else 0
 
    # Quality mappings
    input_dict["KitchenQual"]   = quality_map[KitchenQual]
    input_dict["ExterQual"]     = quality_map[ExterQual]
    input_dict["BsmtQual"]      = quality_map[BsmtQual]
    input_dict["FireplaceQu"]   = quality_map[FireplaceQu]
 
    # Engineered features
    input_dict["TotalSF"]       = GrLivArea + TotalBsmtSF
    input_dict["TotalBath"]     = FullBath + (0.5 * HalfBath)
    input_dict["RemodAge"]      = 2010 - YearRemodAdd
 
    # Neighborhood one-hot (if present in features)
    neighborhood_col = f"Neighborhood_{Neighborhood}"
    if neighborhood_col in input_dict:
        input_dict[neighborhood_col] = 1
 
    # Create dataframe
    input_df = pd.DataFrame([input_dict])
 
    # Scale
    input_scaled = scaler.transform(input_df)
 
    # Predict (model was trained on log1p target)
    log_pred  = model.predict(input_scaled)[0]
    price_pred = np.expm1(log_pred)
 
    # Display Result
    st.subheader("🎯 Predicted House Price")
    st.success(f"💰 Estimated Sale Price: **${price_pred:,.0f}**")
 
    # Price Range
    low  = price_pred * 0.91
    high = price_pred * 1.09
    st.info(f"📊 Likely Price Range: **${low:,.0f}** — **${high:,.0f}** (±9% avg error)")
 
    # Buyer Category
    st.subheader("👥 Buyer Profile")
    if price_pred < 100000:
        st.write("🏘️ Budget Segment — Suitable for first time buyers")
    elif price_pred < 150000:
        st.write("🏠 Mid-Low Segment — Good for small families")
    elif price_pred < 220000:
        st.write("🏡 Mid Range Segment — Comfortable family home")
    elif price_pred < 280000:
        st.write("🏰 Upper-Mid Segment — Premium location or quality")
    else:
        st.write("🌟 Luxury Segment — High end property")
 
# Footer
st.markdown("---")
st.markdown("**PRCP-1020 — House Price Prediction | XGBoost Model**")
