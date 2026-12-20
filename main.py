import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


# Load dataset
BASE_DIR = Path(__file__).resolve().parent
df = pd.read_csv(BASE_DIR / "house_prices_practice.csv")

# Separate features and target
X = df.drop(columns=["SalePrice", "Id"])
y = df["SalePrice"]

# Train / Test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Feature scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Model evaluation
y_pred = model.predict(X_test)
score = r2_score(y_test, y_pred)

print("R2 Score = {:.4f}".format(score))

# User input
print("\nEnter house information:")

overall_qual = int(input("Overall Quality: "))
gr_liv_area = int(input("Living Area: "))
garage_cars = int(input("Garage Cars: "))
total_bsmt_sf = int(input("Total Basement Area: "))
year_built = int(input("Year Built: "))
full_bath = int(input("Full Bath: "))
bedroom_abv_gr = int(input("Bedrooms: "))
lot_area = int(input("Lot Area: "))

# Create user input DataFrame
user_data = pd.DataFrame([{
    "OverallQual": overall_qual,
    "GrLivArea": gr_liv_area,
    "GarageCars": garage_cars,
    "TotalBsmtSF": total_bsmt_sf,
    "YearBuilt": year_built,
    "FullBath": full_bath,
    "BedroomAbvGr": bedroom_abv_gr,
    "LotArea": lot_area
}])

# Match training feature order
user_data = user_data[X.columns]

# Scale user input
user_data_scaled = scaler.transform(user_data)

# Predict house price
predicted_price = model.predict(user_data_scaled)

print("\nPredicted House Price: {:,.2f}".format(predicted_price[0]))
