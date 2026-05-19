import streamlit as st
import joblib
import numpy as np
import pandas as pd

# ── Page Config ───────────────────────────────────────────────
st.set_page_config(
    page_title="PCOS Care AI",
    page_icon="🌸",
    layout="centered"
)

# ── Load Model ────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model = joblib.load('models/pcos_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    return model, scaler

@st.cache_resource
def load_model():
    model = joblib.load('models/pcos_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    medians = joblib.load('models/training_medians.pkl')
    return model, scaler, medians

model, scaler, medians = load_model()

# ── Type Labels ───────────────────────────────────────────────
TYPE_INFO = {
    0: {
        "label": "No PCOS Detected",
        "icon": "✅",
        "color": "success",
        "desc": "No significant PCOS indicators found based on your inputs."
    },
    1: {
        "label": "Type A — Classic PCOS",
        "icon": "🔴",
        "color": "error",
        "desc": "Hyperandrogenism + Irregular Cycles + Polycystic Ovaries. Most common and severe form."
    },
    2: {
        "label": "Type B — Non-PCO PCOS",
        "icon": "🟠",
        "color": "warning",
        "desc": "Hyperandrogenism + Irregular Cycles. No polycystic ovaries on ultrasound."
    },
    3: {
        "label": "Type C — Ovulatory PCOS",
        "icon": "🟡",
        "color": "warning",
        "desc": "Hyperandrogenism + Polycystic Ovaries. Cycles are regular."
    },
    4: {
        "label": "Type D — Other PCOS",
        "icon": "🔵",
        "color": "info",
        "desc": "Mixed or mild PCOS indicators. Further clinical evaluation recommended."
    },
}

# ── UI ────────────────────────────────────────────────────────
st.title("🌸 PCOS Care AI")
st.caption("Enter your details below to predict your PCOS type.")
st.divider()

# ── Section 1: Basic Info ─────────────────────────────────────
st.subheader("Basic Information")

col1, col2, col3 = st.columns(3)
with col1:
    age = st.number_input("Age (years)", min_value=18, max_value=50, value=25)
with col2:
    weight = st.number_input("Weight (kg)", min_value=30.0, max_value=150.0, value=60.0)
with col3:
    height = st.number_input("Height (cm)", min_value=100.0, max_value=200.0, value=160.0)

bmi = weight / ((height / 100) ** 2)
st.info(f"📊 Calculated BMI: **{bmi:.2f}**")

st.divider()

# ── Section 2: Menstrual Health ───────────────────────────────
st.subheader("Menstrual Health")

col1, col2 = st.columns(2)
with col1:
    cycle = st.selectbox("Cycle Type", ["Regular", "Irregular"])
    cycle_val = 2 if cycle == "Regular" else 4
with col2:
    cycle_length = st.number_input("Cycle Length (days)", min_value=20, max_value=90, value=28)

st.divider()

# ── Section 3: Symptoms ───────────────────────────────────────
st.subheader("Symptoms")

col1, col2 = st.columns(2)
with col1:
    hair_growth = st.selectbox("Unusual Hair Growth", ["No", "Yes"])
    acne = st.selectbox("Acne / Pimples", ["No", "Yes"])
    skin_dark = st.selectbox("Skin Darkening", ["No", "Yes"])
with col2:
    hair_loss = st.selectbox("Hair Loss", ["No", "Yes"])
    weight_gain = st.selectbox("Unexplained Weight Gain", ["No", "Yes"])

st.divider()

# ── Section 4: Lifestyle ──────────────────────────────────────
st.subheader("Lifestyle")

col1, col2 = st.columns(2)
with col1:
    fast_food = st.selectbox("Regular Fast Food Consumption", ["No", "Yes"])
with col2:
    exercise = st.selectbox("Regular Exercise", ["No", "Yes"])

st.divider()

# ── Section 5: Medical Reports ────────────────────────────────
st.subheader("Medical Reports (if available)")
st.caption("Leave default values if reports are not available.")

col1, col2, col3 = st.columns(3)
with col1:
    amh = st.number_input("AMH (ng/L)", min_value=0.0, max_value=20.0, value=2.0)
with col2:
    lh = st.number_input("LH (mIU/L)", min_value=0.0, max_value=50.0, value=5.0)
with col3:
    fsh = st.number_input("FSH (mIU/L)", min_value=0.0, max_value=30.0, value=4.0)

col1, col2 = st.columns(2)
with col1:
    follicle_l = st.number_input("Follicles — Left Ovary", min_value=0, max_value=30, value=5)
with col2:
    follicle_r = st.number_input("Follicles — Right Ovary", min_value=0, max_value=30, value=5)

st.divider()

# ── Predict ───────────────────────────────────────────────────
if st.button("🔍 Predict PCOS Type", use_container_width=True, type="primary"):

    # Convert Yes/No to 1/0
    hair_growth_val = 1 if hair_growth == "Yes" else 0
    acne_val        = 1 if acne == "Yes" else 0
    skin_dark_val   = 1 if skin_dark == "Yes" else 0
    hair_loss_val   = 1 if hair_loss == "Yes" else 0
    weight_gain_val = 1 if weight_gain == "Yes" else 0
    fast_food_val   = 1 if fast_food == "Yes" else 0
    exercise_val    = 1 if exercise == "Yes" else 0

    # Feature Engineering — same as training
    ha_flag  = int((amh >= 3.5) or hair_growth_val or acne_val or skin_dark_val)
    oa_flag  = int((cycle_val != 2) or (cycle_length > 35))
    pco_flag = int((follicle_l >= 9) or (follicle_r >= 9))

    lh_fsh_ratio     = lh / fsh if fsh != 0 else 0.0
    total_follicles  = follicle_l + follicle_r
    avg_follicle_size = 0.0  # not collected from user, default
    symptom_score    = weight_gain_val + hair_growth_val + skin_dark_val + hair_loss_val + acne_val
    lifestyle_risk   = fast_food_val + (1 - exercise_val)
    hcg_combined     = 0.0  # not collected from user, default

    # Build input dict
    input_dict = {
        'Age_yrs': age,
        'Weight_Kg': weight,
        'HeightCm': height,
        'BMI': bmi,
        'CycleR': cycle_val,
        'Cycle_lengthdays': cycle_length,
        'AMHngL': amh,
        'LHmIUL': lh,
        'FSHmIUL': fsh,
        'Follicle_No_L': follicle_l,
        'Follicle_No_R': follicle_r,
        'hair_growthY': hair_growth_val,
        'PimplesY': acne_val,
        'Skin_darkening_Y': skin_dark_val,
        'Hair_lossY': hair_loss_val,
        'Weight_gainY': weight_gain_val,
        'Fast_food_Y': fast_food_val,
        'RegExerciseY': exercise_val,
        'HA_flag': ha_flag,
        'OA_flag': oa_flag,
        'PCO_flag': pco_flag,
        'lh_fsh_ratio': lh_fsh_ratio,
        'total_follicles': total_follicles,
        'Avg_Follicle_Size': avg_follicle_size,
        'Symptom_Score': symptom_score,
        'Lifestyle_Risk': lifestyle_risk,
        'HCG_combined': hcg_combined,
    }

    input_df = pd.DataFrame([input_dict])

    # Add any missing columns with median
    for col in scaler.feature_names_in_:
        if col not in input_df.columns:
            input_df[col] = medians.get(col, 0)

    input_df = input_df[scaler.feature_names_in_]

    # Scale
    input_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_scaled)[0]

    # Show result
    info = TYPE_INFO[prediction]
    st.markdown("## Result")

    if prediction == 0:
        st.success(f"{info['icon']} **{info['label']}**\n\n{info['desc']}")
    elif prediction in [1, 2]:
        st.error(f"{info['icon']} **{info['label']}**\n\n{info['desc']}")
    else:
        st.warning(f"{info['icon']} **{info['label']}**\n\n{info['desc']}")

    st.caption("⚕️ This is an AI-based prediction only. Please consult a doctor for clinical diagnosis.")