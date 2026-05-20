# 🌸 PCOS Care AI

Early detection. Better care.

---

## The Problem

PCOS is one of the most underdiagnosed conditions in women — not because it's rare, but because it looks different in every patient. One woman may have irregular cycles. Another may have hormonal imbalance but regular periods. Same diagnosis, completely different biology.

Generic treatment doesn't work when the condition itself isn't generic.

## What This Does

PCOS Care AI analyzes clinical symptoms, hormonal levels, and lifestyle factors to classify PCOS into one of four subtypes defined by the Rotterdam Criteria — the gold standard in PCOS diagnosis.

The goal isn't to replace doctors. It's to give patients and clinicians a clearer starting point.

## PCOS Subtypes

| Type | Clinical Profile |
|------|-----------------|
| **Type A** | Hyperandrogenism + Irregular Cycles + Polycystic Ovaries |
| **Type B** | Hyperandrogenism + Irregular Cycles |
| **Type C** | Hyperandrogenism + Polycystic Ovaries (cycles regular) |
| **Type D** | Atypical / Mixed presentation |

## Under The Hood

- 541 patient records across 42 clinical features
- Feature engineering using Rotterdam Criteria (HA, OA, PCO flags)
- Class imbalance handled with SMOTE
- Random Forest Classifier — 90% accuracy
- Deployed as an interactive Streamlit web app

## Tech Stack

Python • Scikit-learn • Streamlit • Pandas • NumPy • Matplotlib • SMOTE

## Run Locally

```bash
git clone https://github.com/12prachi-code/pcos-care.git
cd pcos-care
pip install -r requirements.txt
streamlit run app.py
```

---

*This tool is for informational purposes only. Always consult a qualified healthcare professional for diagnosis and treatment.*
