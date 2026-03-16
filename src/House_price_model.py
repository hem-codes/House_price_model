import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# Load dataset
df = pd.read_csv("C:data/house_prices.csv")

# Function to parse Indian currency format (Lac, Cr)
def parse_amount(val):
    if pd.isna(val) or val == 'Call for Price':
        return np.nan
    val = str(val).strip()
    try:
        if 'Cr' in val:
            return float(val.replace('Cr', '').strip()) * 10000000
        elif 'Lac' in val:
            return float(val.replace('Lac', '').strip()) * 100000
        else:
            return np.nan
    except:
        return np.nan

# Parse the Amount column as target
df['Amount_Numeric'] = df['Amount(in rupees)'].apply(parse_amount)

# Remove rows where amount is missing
df = df[df['Amount_Numeric'].notna()].copy()

# Function to extract numeric values from string columns
def extract_numeric(val):
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            cleaned = val.replace('>', '').replace('<', '').replace('sqft', '').replace(',', '').strip()
            if cleaned and cleaned != '+':
                return float(cleaned.split()[0])
        except:
            return np.nan
    return np.nan

# Convert numeric columns
numeric_cols = ['Bathroom', 'Balcony', 'Car Parking', 'Carpet Area', 'Super Area', 'Floor']
for col in numeric_cols:
    if col in df.columns:
        df[col] = df[col].apply(extract_numeric)

# Select numeric features and categorical features with good data coverage
numeric_features = ['Bathroom', 'Balcony', 'Floor', 'Carpet Area']
categorical_features = ['Furnishing', 'Status']

# Prepare dataset: select required columns
columns_needed = numeric_features + categorical_features + ['Amount_Numeric']
df_model = df[columns_needed].copy()

# Encode categorical variables
for col in categorical_features:
    le = LabelEncoder()
    df_model[col + '_encoded'] = le.fit_transform(df_model[col].astype(str))

# Now drop rows with missing numeric values (keep only clean complete rows)
for col in numeric_features:
    df_model = df_model[pd.notna(df_model[col])]

# Final list of features
final_numeric_features = numeric_features.copy()
final_cat_features = [col + '_encoded' for col in categorical_features]
final_features = final_numeric_features + final_cat_features

# Select final clean dataset
df_clean = df_model[final_features + ['Amount_Numeric']].copy()

# Verify no NaN remains
df_clean = df_clean.dropna()

print(f"Dataset shape after cleaning: {df_clean.shape}")
print(f"Features used: {final_features}")
print(f"Target: Property Amount in Rupees\n")

# Separate features and target
X = df_clean[final_features]
y = df_clean['Amount_Numeric']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# Make predictions
predictions = model.predict(X_test_scaled)

# Evaluate model
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("="*70)
print("MODEL PERFORMANCE")
print("="*70)
print(f"R² Score: {r2:.4f} (explains {r2*100:.2f}% of price variance)")
print(f"RMSE: ₹{rmse:,.2f}")
print(f"MAE: ₹{mae:,.2f}")

print("\n" + "="*70)
print("FEATURE IMPORTANCE (Coefficients)")
print("="*70)
coef_df = pd.DataFrame({
    'Feature': final_features,
    'Coefficient': model.coef_
}).sort_values('Coefficient', key=abs, ascending=False)

for idx, row in coef_df.iterrows():
    print(f"  {row['Feature']:20s}: ₹{row['Coefficient']:>20,.2f}")

print("\n" + "="*70)
print("SAMPLE PREDICTIONS (First 5 Test Samples)")
print("="*70)
for i in range(min(5, len(X_test))):
    print(f"\nSample {i+1}:")
    for j, feature in enumerate(final_features):
        print(f"  {feature:20s}: {X_test.iloc[i, j]:>15.2f}")
    actual = y_test.iloc[i]
    pred = predictions[i]
    error_pct = (abs(actual - pred) / actual * 100) if actual != 0 else 0
    print(f"  {'Actual Price':20s}: ₹{actual:>15,.0f}")
    print(f"  {'Predicted Price':20s}: ₹{pred:>15,.0f}")
    print(f"  {'Error':20s}: ₹{abs(actual - pred):>15,.0f} ({error_pct:.1f}%)")