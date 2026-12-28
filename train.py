
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# Load dataset
df = pd.read_csv("housing.csv")

df.columns = df.columns.str.strip()
df.rename(columns={"6longitude": "longitude"}, inplace=True)

# Remove missing values
df = df.dropna()

# Separate input and target
X_raw = df.drop("median_house_value", axis=1).copy()
y = df["median_house_value"]

# Save numeric input ranges
numeric_columns = X_raw.select_dtypes(
    include="number"
).columns.tolist()

input_ranges = {
    col: {
        "min": float(X_raw[col].min()),
        "max": float(X_raw[col].max())
    }
    for col in numeric_columns
}

# Save categories
categories = sorted(
    X_raw["ocean_proximity"].astype(str).unique().tolist()
)

# Encode categorical column
X = pd.get_dummies(
    X_raw,
    columns=["ocean_proximity"]
)

columns = X.columns.tolist()

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

mae = mean_absolute_error(
    y_test,
    predictions
)

# Save trained model
joblib.dump({
    "model": model,
    "mae": float(mae),
    "columns": columns,
    "input_ranges": input_ranges,
    "categories": categories
}, "house_price_model.pkl")

print("Model Trained Successfully!")
print("MAE:", round(mae, 2))
print("Model Saved Successfully!")
