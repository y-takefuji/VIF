import pandas as pd
import numpy as np
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.ensemble import RandomForestRegressor

print("=" * 60)
print("Step 1: Loading dataset and dropping the first column")
print("=" * 60)
df = pd.read_csv("Soil_microbe_dataset.csv")
df = df.drop(df.columns[0], axis=1)
print("Done.")

# 2. Shape of dataset
print("\n" + "=" * 60)
print("Step 2: Dataset shape")
print("=" * 60)
print("Shape of dataset:", df.shape)

# 3. Target variable and its distribution
print("\n" + "=" * 60)
print("Step 3: Target distribution")
print("=" * 60)
target = "CO2_Emission (?g/g/day)"
print(df[target].describe())
print("\nTarget value counts (first 10 unique values):")
print(df[target].value_counts().head(10))

# 4. Data types for possible encoding
print("\n" + "=" * 60)
print("Step 4: Data types")
print("=" * 60)
print(df.dtypes)

# Separate features and target
X = df.drop(columns=[target])
y = df[target]

# Identify categorical and numerical columns
cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
print("\nCategorical columns (need encoding):", cat_cols)
print("Numerical columns:", num_cols)

# Encode categorical variables only (one-hot, no scaling)
X_encoded = pd.get_dummies(X, columns=cat_cols, drop_first=True, dtype=float)
print("Features after encoding:", X_encoded.shape[1])

# 5. VIF (Variance Inflation Factor)
print("\n" + "=" * 60)
print("Step 5: Computing VIF")
print("=" * 60)
X_vif = X_encoded.loc[:, X_encoded.std() > 0]  # remove constant columns
X_vif_const = X_vif.assign(const=1)
n_features = X_vif.shape[1]
vif_values = []
for i in range(n_features):
    vif_values.append(variance_inflation_factor(X_vif_const.values, i))
    print(f"  [{i + 1}/{n_features}] VIF computed for: {X_vif.columns[i]} = {vif_values[-1]:.4f}")
vif_df = pd.DataFrame({"Variable": X_vif.columns, "VIF": vif_values})
print("VIF done.")

# 6. RFRI (Random Forest Redundancy Index) using out-of-bag R²
print("\n" + "=" * 60)
print("Step 6: Computing RFRI (OOB R²)")
print("=" * 60)
rfri_values = []
for idx, col in enumerate(X_vif.columns, start=1):
    print(f"  [{idx}/{n_features}] Training Random Forest for: {col} ...", end=" ", flush=True)
    X_other = X_vif.drop(columns=[col])
    y_col = X_vif[col]
    rf = RandomForestRegressor(
        n_estimators=100,
        oob_score=True,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_other, y_col)
    rfri_values.append(rf.oob_score_)
    print(f"RFRI (OOB R²) = {rf.oob_score_:.4f}")
rfri_df = pd.DataFrame({"Variable": X_vif.columns, "RFRI": rfri_values})
print("RFRI done.")

# 7. Combine into result table and save
print("\n" + "=" * 60)
print("Step 7: Saving results")
print("=" * 60)
result = vif_df.merge(rfri_df, on="Variable")
result = result.sort_values("VIF", ascending=False).reset_index(drop=True)
print("\nResult table:")
print(result)
result.to_csv("result.csv", index=False)
print("\nSaved to result.csv")
print("All steps completed.")