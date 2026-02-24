 # ==========================================================
# TRAIN ALL MODELS – FIXED FOR YOUR DATASET COLUMNS
# ==========================================================

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report

# ----------------------------------------------------------
# 1️⃣ Load dataset
# ----------------------------------------------------------
DATA_PATH = "/content/clinical_dashboard_app/ambulance_dataset_5000.csv"
df = pd.read_csv(DATA_PATH)

# Normalize column names
df.columns = df.columns.str.strip().str.lower()

print("✅ Columns found in dataset:")
print(df.columns.tolist())

# ----------------------------------------------------------
# 2️⃣ Rename columns to standard ML-friendly names
# (THIS FIXES YOUR ERROR)
# ----------------------------------------------------------
column_mapping = {
    "heart_rate": "heart_rate_bpm",
    "heart_rate_bpm": "heart_rate_bpm",

    "systolic_bp": "systolic_bp_mmhg",
    "systolic_bp_reading": "systolic_bp_mmhg",

    "diastolic_bp": "diastolic_bp_mmhg",
    "diastolic_bp_reading": "diastolic_bp_mmhg",

    "respiratory_rate": "respiratory_rate_bpm",
    "respiratory_rate_bpm": "respiratory_rate_bpm",

    "spo2": "spo2_percent",
    "spo2_percent": "spo2_percent",

    "temperature": "temperature_c",
    "temperature_c": "temperature_c"
}

df.rename(columns=column_mapping, inplace=True)

# ----------------------------------------------------------
# 3️⃣ Define features (NOW SAFE)
# ----------------------------------------------------------
features = [
    "age",
    "heart_rate_bpm",
    "systolic_bp_mmhg",
    "diastolic_bp_mmhg",
    "respiratory_rate_bpm",
    "spo2_percent",
    "temperature_c"
]

# Check missing columns
missing = [col for col in features if col not in df.columns]
if missing:
    raise ValueError(f"❌ Missing required columns: {missing}")

# Drop rows with missing values
df.dropna(subset=features, inplace=True)

# ----------------------------------------------------------
# 4️⃣ Create Critical_Status label (if not present)
# ----------------------------------------------------------
if "critical_status" not in df.columns:
    df["critical_status"] = 0
    df.loc[
        (df["spo2_percent"] < 90) | (df["heart_rate_bpm"] > 120),
        "critical_status"
    ] = 2
    df.loc[
        (df["spo2_percent"] < 94) & (df["critical_status"] == 0),
        "critical_status"
    ] = 1

# ----------------------------------------------------------
# 5️⃣ Train/Test Split
# ----------------------------------------------------------
X = df[features]
y = df["critical_status"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ----------------------------------------------------------
# 6️⃣ Scaling
# ----------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ----------------------------------------------------------
# 7️⃣ Train SVM Model
# ----------------------------------------------------------
model = SVC(kernel="rbf", C=1, gamma="scale", probability=True)
model.fit(X_train_scaled, y_train)

# ----------------------------------------------------------
# 8️⃣ Evaluation
# ----------------------------------------------------------
y_pred = model.predict(X_test_scaled)
print("\n📊 MODEL EVALUATION\n")
print(classification_report(y_test, y_pred))

# ----------------------------------------------------------
# 9️⃣ Save Model & Scaler
# ----------------------------------------------------------
MODEL_DIR = "/content/clinical_dashboard_app/ml_models"
model_path = f"{MODEL_DIR}/svm_model.pkl"
scaler_path = f"{MODEL_DIR}/scaler.pkl"

joblib.dump(model, model_path)
joblib.dump(scaler, scaler_path)

print("\n✅ SVM model & scaler saved successfully")
print("📁", model_path)
print("📁", scaler_path)