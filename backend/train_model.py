import os, json, warnings
import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings("ignore")

from sklearn.model_selection  import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing    import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.compose          import ColumnTransformer
from sklearn.pipeline         import Pipeline
from sklearn.ensemble         import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model     import LogisticRegression
from sklearn.tree             import DecisionTreeClassifier
from sklearn.metrics          import (accuracy_score, classification_report,
                                      confusion_matrix, f1_score, roc_auc_score)
from imblearn.over_sampling   import SMOTE

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("⚠  XGBoost not installed — skipping XGBoost model")

# ─────────────────────────────────────────────────────────────
# 1. LOAD DATASET
# ─────────────────────────────────────────────────────────────
CSV_PATH = r"C:\Users\vinod\Desktop\CrashSightpro\backend\data.csv"
# If dataset file not found, generate a realistic synthetic one
if not os.path.exists(CSV_PATH):
    print(f"⚠  '{CSV_PATH}' not found — generating synthetic dataset …")
    np.random.seed(42)
    N = 12316
    def rng(a,b,n): return np.random.randint(a,b+1,n)
    def pick(choices, probs, n): return np.random.choice(choices, n, p=probs)

    road_cond    = pick(["Dry","Wet","Icy","Snowy","Under Construction"],     [.50,.22,.12,.10,.06], N)
    weather      = pick(["Clear","Rainy","Foggy","Snowy","Windy"],             [.52,.20,.12,.10,.06], N)
    vehicle      = pick(["Car","Truck","Motorcycle","Bus","Bicycle","Other"],  [.45,.18,.14,.10,.08,.05], N)
    collision    = pick(["Rear-end","Head-on","Side-swipe","Rollover","Other"],[.35,.25,.18,.12,.10], N)
    road_type    = pick(["Two-lane","Four-lane","Highway","Roundabout","One-way"],[.30,.28,.20,.12,.10], N)
    light_cond   = pick(["Daylight","Dusk/Dawn","Night-lit","Night-unlit"],    [.55,.08,.22,.15], N)
    driver_sex   = pick(["Male","Female"],                                     [.72,.28], N)
    edu          = pick(["Illiterate","Primary","Secondary","University+"],    [.15,.25,.35,.25], N)
    ownership    = pick(["Private","Government","Other"],                      [.55,.35,.10], N)
    pedestrian   = pick(["Not Pedestrian","Pedestrian Crossing","Jaywalking"], [.65,.20,.15], N)
    age          = rng(18, 75, N)
    experience   = rng(0, 40, N)
    num_vehicles = rng(1, 5, N)
    speed        = rng(10, 180, N)
    alcohol      = np.random.choice([0,1], N, p=[.85,.15])
    seatbelt     = np.random.choice([0,1], N, p=[.20,.80])
    hour         = rng(0, 23, N)

    score = ((speed/180)*3 + alcohol*1.5 + (1-seatbelt)
             + np.where(road_cond=="Icy",1.2, np.where(road_cond=="Snowy",1.0, np.where(road_cond=="Wet",.6,0)))
             + np.where(weather=="Foggy",.8, np.where(weather=="Snowy",.6, np.where(weather=="Rainy",.4,0)))
             + np.where(vehicle=="Motorcycle",.8, np.where(vehicle=="Truck",.5,0))
             + np.where((hour>=22)|(hour<=5),.5,0)
             + np.where(age<25,.4,0) + np.where(experience<2,.5,0)
             + np.where(collision=="Head-on",1.0, np.where(collision=="Rollover",.8,0))
             + np.where(light_cond=="Night-unlit",.6,0)
             + np.random.normal(0,.4,N))
    severity = np.where(score<2,"Slight Injury",
               np.where(score<3.5,"Serious Injury","Fatal Injury"))

    df = pd.DataFrame({
        "Time_of_Accident": hour, "Day_of_Week": rng(0,6,N),
        "Age_band_of_driver": age, "Sex_of_driver": driver_sex,
        "Educational_level": edu, "Vehicle_driver_relation": ownership,
        "Driving_experience": experience, "Type_of_vehicle": vehicle,
        "Owner_of_vehicle": ownership, "Service_year_of_vehicle": rng(0,20,N),
        "Defect_of_vehicle": pick(["None","Tyre burst","Brake failure","Other"],[.70,.12,.10,.08],N),
        "Area_accident_occured": pick(["Residential","Office areas","Church areas","Market areas","Industrial area"],[.30,.25,.15,.15,.15],N),
        "Lanes_or_Medians": pick(["Two-way (no median)","Two-way (divided)","One-way","Unknown"],[.35,.30,.25,.10],N),
        "Road_allignment": road_type,
        "Types_of_Junction": pick(["No junction","Y-Shape","Crossing","T-Shape","O-Shape"],[.35,.20,.20,.15,.10],N),
        "Road_surface_type": road_cond,
        "Road_surface_conditions": pick(["Dry","Wet","Snow","Flood"],[.55,.25,.12,.08],N),
        "Light_conditions": light_cond,
        "Weather_conditions": weather,
        "Type_of_collision": collision,
        "Number_of_vehicles_involved": num_vehicles,
        "Number_of_casualties": rng(0,5,N),
        "Vehicle_movement": pick(["Going straight","U-Turn","Moving slowly","Reversing","Other"],[.45,.20,.15,.10,.10],N),
        "Casualty_class": pick(["Driver","Passenger","Pedestrian"],[.40,.35,.25],N),
        "Sex_of_casualty": driver_sex,
        "Age_band_of_casualty": rng(0,80,N),
        "Casualty_severity": pick(["Slight Injury","Serious Injury","Fatal Injury"],[.45,.35,.20],N),
        "Work_of_casuality": pick(["Driver","Student","Employee","Unemployed"],[.40,.20,.25,.15],N),
        "Fitness_of_casuality": pick(["Normal","Drunk","Fatigued"],[.75,.15,.10],N),
        "Pedestrian_movement": pedestrian,
        "Cause_of_accident": pick(["No distancing","Changing lane","No priority","Overtaking","Other"],[.30,.20,.20,.15,.15],N),
        "Accident_severity": severity,
    })
    df.to_csv(CSV_PATH, index=False)
    print(f"✅ Synthetic dataset saved → {CSV_PATH}  ({N} rows)")

df = pd.read_csv(CSV_PATH)

# Map numeric severity to text labels (only if column contains numbers)
if df["Accident_severity"].dtype in ['int64', 'float64'] or \
   df["Accident_severity"].astype(str).str.strip().isin(["0","1","2"]).any():
    severity_map = {
        0: "Slight Injury",  "0": "Slight Injury",
        1: "Serious Injury", "1": "Serious Injury",
        2: "Fatal Injury",   "2": "Fatal Injury",
    }
    df["Accident_severity"] = df["Accident_severity"].astype(str).str.strip().map(severity_map)
print(f"\n📦 Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"   Target column: 'Accident_severity'")
print(f"   Class distribution:\n{df['Accident_severity'].value_counts()}\n")

# ─────────────────────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────
# 2. PREPROCESSING (FIXED VERSION)
# ─────────────────────────────────────────────────────────────
TARGET = "Accident_severity"

# Drop rows where target is missing
df.dropna(subset=[TARGET], inplace=True)

# Convert target to string safely
df[TARGET] = df[TARGET].astype(str).str.strip()

# Drop columns with >50% missing or target column
drop_cols = [c for c in df.columns if df[c].isnull().mean() > 0.5 or c == TARGET]
feature_df = df.drop(columns=drop_cols)

# 🔹 STEP 1: Separate columns FIRST
num_cols = feature_df.select_dtypes(include=["number"]).columns.tolist()
cat_cols = feature_df.select_dtypes(include=["object"]).columns.tolist()

# 🔹 STEP 2: Handle numeric columns
for col in num_cols:
    feature_df[col] = pd.to_numeric(feature_df[col], errors='coerce')
    feature_df[col].fillna(feature_df[col].median(), inplace=True)

# 🔹 STEP 3: Handle categorical columns
for col in cat_cols:
    feature_df[col].fillna(
        feature_df[col].mode()[0] if not feature_df[col].mode().empty else "Unknown",
        inplace=True
    )

# 🔹 FINAL SAFETY: remove any leftover NaN
feature_df = feature_df.fillna(0)

print(f"   Numeric features : {len(num_cols)}")
print(f"   Categorical features: {len(cat_cols)}")


# Encode target
le_target = LabelEncoder()
y = le_target.fit_transform(df[TARGET].str.strip())
X = feature_df

preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
])

print(df['Accident_severity'].head())
print(df['Accident_severity'].value_counts(dropna=False))
print(df.shape)
# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# SMOTE for class imbalance
X_train_t = preprocessor.fit_transform(X_train)
X_test_t  = preprocessor.transform(X_test)

smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X_train_t, y_train)
print(f"\n⚖  After SMOTE: {dict(zip(*np.unique(y_res, return_counts=True)))}")

# ─────────────────────────────────────────────────────────────
# 3. TRAIN MULTIPLE MODELS
# ─────────────────────────────────────────────────────────────
models = {
    "Random Forest": RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_leaf=1,
    random_state=42,
    n_jobs=1
),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42),
    "Logistic Regression": LogisticRegression(
        max_iter=1000, C=1.0, class_weight="balanced", random_state=42),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=10, class_weight="balanced", random_state=42),
}
if HAS_XGB:
    models["XGBoost"] = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        use_label_encoder=False, eval_metric="mlogloss",
        random_state=42, n_jobs=-1)

results = {}
print("\n" + "─"*60)
print("  MODEL TRAINING & EVALUATION")
print("─"*60)

for name, model in models.items():
    model.fit(X_res, y_res)
    preds  = model.predict(X_test_t)
    acc    = accuracy_score(y_test, preds)
    f1     = f1_score(y_test, preds, average="weighted")
    try:
        proba  = model.predict_proba(X_test_t)
        auc    = roc_auc_score(y_test, proba, multi_class="ovr", average="weighted")
    except:
        auc = 0.0
    cv_acc = cross_val_score(model, X_res, y_res, cv=2, scoring="accuracy", n_jobs=1).mean()
    results[name] = {"accuracy":acc,"f1":f1,"auc":auc,"cv":cv_acc,"model":model,"preds":preds}
    print(f"\n  {name}")
    print(f"    Accuracy : {acc:.4f}  |  F1 : {f1:.4f}  |  AUC : {auc:.4f}  |  CV : {cv_acc:.4f}")
    print(classification_report(y_test, preds, target_names=le_target.classes_, zero_division=0))

# ─────────────────────────────────────────────────────────────
# 4. SELECT BEST MODEL
# ─────────────────────────────────────────────────────────────
best_name = max(results, key=lambda k: results[k]["f1"])
best      = results[best_name]
print(f"\n🏆 Best model: {best_name}  (F1={best['f1']:.4f}, Acc={best['accuracy']:.4f})")

# ─────────────────────────────────────────────────────────────
# 5. SAVE ARTIFACTS
# ─────────────────────────────────────────────────────────────
joblib.dump(best["model"],   "model.pkl")
joblib.dump(preprocessor,    "preprocessor.pkl")
joblib.dump(le_target,       "label_encoder.pkl")
joblib.dump({"num_cols": num_cols, "cat_cols": cat_cols,
             "feature_names": list(X.columns)}, "feature_info.pkl")

# Metrics JSON
cm = confusion_matrix(y_test, best["preds"]).tolist()
metrics = {
    "best_model": best_name,
    "accuracy": round(best["accuracy"], 4),
    "f1_weighted": round(best["f1"], 4),
    "auc_roc": round(best["auc"], 4),
    "cv_accuracy": round(best["cv"], 4),
    "classes": list(le_target.classes_),
    "confusion_matrix": cm,
    "all_models": {k: {"accuracy": round(v["accuracy"],4), "f1": round(v["f1"],4), "auc": round(v["auc"],4)} for k,v in results.items() if k != "model"},
}
with open("model_metrics.json","w") as f:
    json.dump(metrics, f, indent=2)

print("\n💾 Saved: model.pkl | preprocessor.pkl | label_encoder.pkl | feature_info.pkl | model_metrics.json")

# ─────────────────────────────────────────────────────────────
# 6. PLOTS
# ─────────────────────────────────────────────────────────────
# Confusion Matrix
plt.figure(figsize=(7,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=le_target.classes_, yticklabels=le_target.classes_)
plt.title(f"Confusion Matrix — {best_name}", fontsize=13)
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=150); plt.close()

# Feature importance (tree models)
if hasattr(best["model"], "feature_importances_"):
    ohe_features = (preprocessor.named_transformers_["cat"]
                    .get_feature_names_out(cat_cols).tolist())
    all_features = num_cols + ohe_features
    fi = pd.Series(best["model"].feature_importances_, index=all_features[:len(best["model"].feature_importances_)])
    fi = fi.nlargest(15)
    plt.figure(figsize=(10,6))
    fi.sort_values().plot(kind="barh", color="steelblue", edgecolor="black")
    plt.title(f"Top 15 Feature Importances — {best_name}", fontsize=13)
    plt.xlabel("Importance"); plt.tight_layout()
    plt.savefig("feature_importances.png", dpi=150); plt.close()
    # Save top features for API
    top_features = fi.nlargest(12).index.tolist()
    joblib.dump(top_features, "top_features.pkl")
    print(f"\n📊 Top features: {top_features[:5]} …")

# Model comparison bar chart
plt.figure(figsize=(10,5))
model_names = list(results.keys())
accs = [results[m]["accuracy"] for m in model_names]
f1s  = [results[m]["f1"]       for m in model_names]
x = np.arange(len(model_names))
w = 0.35
plt.bar(x-w/2, accs, w, label="Accuracy", color="#4C72B0")
plt.bar(x+w/2, f1s,  w, label="F1-Score", color="#55A868")
plt.xticks(x, model_names, rotation=15, ha="right")
plt.ylim(0.5,1.0); plt.ylabel("Score"); plt.title("Model Comparison")
plt.legend(); plt.tight_layout()
plt.savefig("model_comparison.png", dpi=150); plt.close()

print("\n📊 Saved: confusion_matrix.png | feature_importances.png | model_comparison.png")
print("\n✅ Training complete! Run  python api.py  to start the FastAPI server.\n")