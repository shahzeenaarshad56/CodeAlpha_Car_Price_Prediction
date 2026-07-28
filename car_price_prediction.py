import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

plt.style.use("ggplot")

# Load dataset
df = pd.read_csv("car data.csv")

print("First Five Rows")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())
# Create Car Age
df["Car_Age"] = 2025 - df["Year"]

# Remove unnecessary columns
df.drop(["Car_Name", "Year"], axis=1, inplace=True)

# Encode categorical columns
encoder = LabelEncoder()

df["Fuel_Type"] = encoder.fit_transform(df["Fuel_Type"])
df["Selling_type"] = encoder.fit_transform(df["Selling_type"])
df["Transmission"] = encoder.fit_transform(df["Transmission"])

print("\nProcessed Dataset:")
print(df.head())
# Correlation Heatmap
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Feature Correlation")
plt.show()

# Selling Price Distribution
plt.figure(figsize=(8,5))
sns.histplot(df["Selling_Price"], bins=30, kde=True)
plt.title("Selling Price Distribution")
plt.show()

# Fuel Type Count
plt.figure(figsize=(6,4))
sns.countplot(x="Fuel_Type", data=df)
plt.title("Fuel Type Distribution")
plt.show()

# Car Age vs Selling Price
plt.figure(figsize=(8,5))
sns.scatterplot(x="Car_Age", y="Selling_Price", data=df)
plt.title("Car Age vs Selling Price")
plt.show()

# Present Price vs Selling Price
plt.figure(figsize=(8,5))
sns.scatterplot(x="Present_Price", y="Selling_Price", data=df)
plt.title("Present Price vs Selling Price")
plt.show()
# Prepare Features and Target
X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Model Evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance")
print("----------------------------")
print("Mean Absolute Error :", round(mae, 2))
print("Mean Squared Error  :", round(mse, 2))
print("Root Mean Squared Error :", round(rmse, 2))
print("R2 Score :", round(r2, 2))
# Actual vs Predicted Prices
plt.figure(figsize=(8,6))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Selling Price")
plt.ylabel("Predicted Selling Price")
plt.title("Actual vs Predicted Selling Price")

plt.show()
# Residual Plot
residuals = y_test - y_pred

plt.figure(figsize=(8,6))

sns.histplot(residuals, bins=25, kde=True)

plt.title("Residual Distribution")

plt.show()
print("\nProject Completed Successfully!")