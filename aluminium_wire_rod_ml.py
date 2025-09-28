import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, cross_val_score
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 1. DATA GENERATION / LOADING
DATA_FILE = "aluminium_wire_rod_props.csv"

def simulate_data(n=800):
    rng = np.random.default_rng(42)
    # Simulate manufacturing + process features
    df = pd.DataFrame({
        "CastingTemp_C": rng.normal(710, 6, n),
        "CoolingRate_Cmin": rng.normal(120, 16, n),
        "DrawSpeed_mmin": rng.normal(750, 100, n),
        "RodDia_mm": rng.normal(9.5, 0.2, n),
        "Chem_Purity_pct": rng.normal(99.7, 0.18, n),
        "Alloy_Si_pct": rng.normal(0.2, 0.06, n),
        "Alloy_Mg_pct": rng.normal(0.1, 0.03, n),
        # Properties (to predict)
        "TensileStrength_MPa": None,   
        "Elongation_pct": None,
        "Conductivity_MSperm": None
    })
    # Mapping synthetic process to targets
    tstrength = (
        120 + 0.24*(df["CastingTemp_C"]-700)
        - 0.09*df["CoolingRate_Cmin"]
        + 0.6*df["Chem_Purity_pct"]
        - 40*df["Alloy_Si_pct"]
        + 20*df["Alloy_Mg_pct"]
        + rng.normal(0, 2, n)
    )
    elong = (
        26 - 0.14*(df["DrawSpeed_mmin"]-700)/10
        + 0.6*df["Alloy_Mg_pct"]*100
        + 0.22*df["RodDia_mm"]
        + rng.normal(0, 0.7, n)
    )
    cond = (
        58 + 0.03*df["Chem_Purity_pct"]
        - 2.0*df["Alloy_Si_pct"]
        - 0.8*df["Alloy_Mg_pct"]
        + rng.normal(0, 0.15, n)
    )
    df["TensileStrength_MPa"] = tstrength
    df["Elongation_pct"] = elong
    df["Conductivity_MSperm"] = cond
    # Add realistic outliers
    inds = rng.choice(n,size=12)
    df.loc[inds,"TensileStrength_MPa"] += rng.normal(24,6,12)
    df.loc[inds,"Conductivity_MSperm"] -= rng.normal(2,0.3,12)
    df.to_csv(DATA_FILE, index=False)
    return df

if os.path.isfile(DATA_FILE):
    df = pd.read_csv(DATA_FILE)
else:
    df = simulate_data()

# 2. OUTLIER DETECTION (ISOLATION FOREST)
features = [
    "CastingTemp_C",
    "CoolingRate_Cmin",
    "DrawSpeed_mmin",
    "RodDia_mm",
    "Chem_Purity_pct",
    "Alloy_Si_pct",
    "Alloy_Mg_pct",
    "TensileStrength_MPa",
    "Elongation_pct",
    "Conductivity_MSperm"
]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[features])

iso = IsolationForest(contamination=0.025, random_state=41)
df["OutlierFlag"] = iso.fit_predict(X_scaled)
df["AnomalyLabel"] = df["OutlierFlag"].map({1:'Normal', -1:'Anomaly'})

# 3. ML REGRESSION PIPELINE
input_cols = [
    "CastingTemp_C",
    "CoolingRate_Cmin",
    "DrawSpeed_mmin",
    "RodDia_mm",
    "Chem_Purity_pct",
    "Alloy_Si_pct",
    "Alloy_Mg_pct"
]
target_cols = [
    "TensileStrength_MPa",
    "Elongation_pct",
    "Conductivity_MSperm"
]
df_clean = df[df["AnomalyLabel"]=="Normal"].reset_index(drop=True)
X, y = df_clean[input_cols], df_clean[target_cols]

# Split, train and evaluate
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=11
)
rf = RandomForestRegressor(n_estimators=260, random_state=7)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("RandomForest Multioutput Regression — Test RMSE: %.4f   R^2: %.4f" % (rmse, r2))

# 4. FEATURE IMPORTANCE PLOT
plt.figure(figsize=(7,3.7))
sns.barplot(
    x=rf.feature_importances_, y=input_cols, palette="viridis"
)
plt.title("Feature Importance (All Targets)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.close()

# 5. PREDICT NEW BATCHES & ALERTS
def predict_new(input_dict):
    testX = pd.DataFrame([input_dict])
    y_pred = rf.predict(testX)[0]
    # Outlier check
    full_vec = np.concatenate([testX.values[0], y_pred])
    iso_pred = iso.predict(scaler.transform([full_vec]))
    return {
        "input": input_dict,
        "output": dict(zip(target_cols, y_pred)),
        "anomaly": bool(iso_pred[0]==-1)
    }

# 6. AUTOMATED REPORT
def generate_report(batch_inputs, filename="wire_rod_report.txt"):
    with open(filename,"w") as f:
        f.write("=== Aluminium Wire Rod ML Quality Report ===\n")
        for i, entry in enumerate(batch_inputs,1):
            pr = predict_new(entry)
            f.write(f"\nBatch {i}:\n")
            for k,v in pr["input"].items(): f.write(f"  {k}: {v}\n")
            for k,v in pr["output"].items(): f.write(f"  Predicted {k}: {v:0.3f}\n")
            lab = "ANOMALY" if pr["anomaly"] else "Normal"
            f.write(f"  Quality Status: {lab}\n")
    print(f"Written report: {filename}")

# 7. HEATMAP OF CORRELATIONS
plt.figure(figsize=(7,5))
sns.heatmap(df[input_cols + target_cols].corr(), annot=True, fmt=".2f", cmap="Spectral")
plt.title("Correlation Matrix: Process vs. Physical Properties")
plt.tight_layout()
plt.savefig("corr_heatmap.png")
plt.close()

# 8. LIVE PREDICTION DEMO
# Example new batch
batch = {
    "CastingTemp_C": 708,
    "CoolingRate_Cmin": 126,
    "DrawSpeed_mmin": 800,
    "RodDia_mm": 9.45,
    "Chem_Purity_pct": 99.9,
    "Alloy_Si_pct": 0.08,
    "Alloy_Mg_pct": 0.12
}
result = predict_new(batch)
print("Live Prediction — Batch\nInput:", batch)
print("Output (Predicted Properties):", result["output"])
print("Quality:", "ANOMALY" if result["anomaly"] else "Normal")

# Save batch results as report
batches = [
    batch,
    # Add one anomalous batch (simulate fault)
    {
      "CastingTemp_C": 735,
      "CoolingRate_Cmin": 40,
      "DrawSpeed_mmin": 950,
      "RodDia_mm": 9.7,
      "Chem_Purity_pct": 98.9,
      "Alloy_Si_pct": 0.77,
      "Alloy_Mg_pct": 0.05
    }
]
generate_report(batches)

# 9. VISUALIZE
def visualize_flagged_points():
    plt.figure(figsize=(8,5))
    temp=df["CastingTemp_C"]
    strength=df["TensileStrength_MPa"]
    mask=(df["AnomalyLabel"]=="Anomaly")
    plt.scatter(temp[~mask],strength[~mask],s=33,c="deepskyblue",label="Normal")
    plt.scatter(temp[mask],strength[mask],s=70,edgecolor="black",c="salmon",label="Anomaly")
    plt.xlabel("Casting Temperature (C)")
    plt.ylabel("Tensile Strength (MPa)")
    plt.title("Physical Property Prediction & Anomaly Detection")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outliers.png")
    plt.close()

visualize_flagged_points()

print("""
=== Aluminium Wire Rod ML Complete ===

Artifacts generated:
- feature_importance.png
- corr_heatmap.png
- outliers.png
- wire_rod_report.txt

You can load your own CSV named 'aluminium_wire_rod_props.csv' (matching columns) to use real data.

""")
