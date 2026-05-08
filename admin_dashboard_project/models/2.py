import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib

# 1. Load dataset (CHANGE filename)
data = pd.read_csv("dataset.csv")

# 2. Split features and target
X = data.drop("target", axis=1)   # change "target"
y = data["target"]                # change "target"

# 3. Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# 4. Train model
model = RandomForestRegressor()
model.fit(X_train, y_train)

# 5. Save model
joblib.dump(model, "model.pkl")

print("Model created successfully!")