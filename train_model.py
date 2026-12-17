import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# ---------------------------------------------------------
# 1. Create a Sample Housing Dataset
# ---------------------------------------------------------
np.random.seed(42)
num_samples = 500

sqft = np.random.randint(600, 4000, num_samples)
bedrooms = np.random.randint(1, 6, num_samples)
bathrooms = np.random.randint(1, 5, num_samples)
age = np.random.randint(0, 30, num_samples)
location_score = np.random.randint(1, 11, num_samples) # 1 (low) to 10 (prime area)

# Realistic Indian house price formula (in Lakhs ₹) + some noise
price_lakhs = (
    0.045 * sqft
    + 6.5 * bedrooms
    + 4.0 * bathrooms
    - 0.6 * age
    + 5.5 * location_score
    + np.random.normal(0, 8, num_samples)
)
price_lakhs = np.clip(price_lakhs, 15, None) # Minimum price 15 Lakhs

df = pd.DataFrame({
    'sqft': sqft,
    'bedrooms': bedrooms,
    'bathrooms': bathrooms,
    'age': age,
    'location_score': location_score,
    'price_lakhs': np.round(price_lakhs, 2)
})

# Introduce a couple of missing values to demonstrate cleaning
df.loc[10, 'sqft'] = np.nan
df.loc[25, 'bathrooms'] = np.nan

# Save raw dataset
df.to_csv('housing_data.csv', index=False)

# ---------------------------------------------------------
# 2. Data Cleaning
# ---------------------------------------------------------
df['sqft'] = df['sqft'].fillna(df['sqft'].median())
df['bathrooms'] = df['bathrooms'].fillna(df['bathrooms'].median())
df.drop_duplicates(inplace=True)

# ---------------------------------------------------------
# 3. Train / Test Split & Linear Regression
# ---------------------------------------------------------
features = ['sqft', 'bedrooms', 'bathrooms', 'age', 'location_score']
X = df[features]
y = df['price_lakhs']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

# ---------------------------------------------------------
# 4. Evaluate Model
# ---------------------------------------------------------
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("=" * 50)
print("      HOUSE PRICE MODEL EVALUATION")
print("=" * 50)
print(f"MAE  (Mean Absolute Error) : ₹{mae:.2f} Lakhs")
print(f"RMSE (Root Mean Sq Error)  : ₹{rmse:.2f} Lakhs")
print(f"R² Score                   : {r2:.4f}")
print("=" * 50)

# ---------------------------------------------------------
# 5. Save Trained Model
# ---------------------------------------------------------
joblib.dump(model, 'house_price_model.joblib')
print("Model saved successfully as 'house_price_model.joblib'!")