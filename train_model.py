from sklearn.ensemble import RandomForestClassifier
import joblib
import numpy as np

# Training data
X = np.array([

    # Safe URLs
    [20,1,0,0,1,0,0],
    [25,2,0,0,1,0,0],
    [30,2,1,0,1,0,0],

    # Phishing URLs
    [120,5,4,1,0,1,5],
    [150,6,5,1,0,1,6],
    [180,7,6,1,0,1,7]

])

# Labels
y = np.array([
    0,
    0,
    0,
    1,
    1,
    1
])

# Train model
model = RandomForestClassifier()

model.fit(X, y)

# Save model
joblib.dump(model, "model.pkl")

print("Model trained successfully!")