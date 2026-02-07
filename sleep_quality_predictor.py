import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load Kaggle dataset (all columns)
full_data = pd.read_csv("Sleep_health_and_lifestyle_dataset.csv")

# Select columns for model
model_data = full_data[
    [
        "Sleep Duration",
        "Physical Activity Level",
        "Stress Level",
        "Quality of Sleep"
    ]
]

# Convert numeric sleep score into categories
def sleep_label(score):
    if score <= 4:
        return "Poor"
    elif score <= 7:
        return "Average"
    else:
        return "Good"

model_data["Sleep Quality"] = model_data["Quality of Sleep"].apply(sleep_label)

# Encode target
model_data["Sleep Quality"] = model_data["Sleep Quality"].map({
    "Poor": 0,
    "Average": 1,
    "Good": 2
})

# Features and target
X = model_data[
    ["Sleep Duration", "Physical Activity Level", "Stress Level"]
]
y = model_data["Sleep Quality"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = LogisticRegression(max_iter=2000)
model.fit(X_train_scaled, y_train)

# Accuracy
y_pred = model.predict(X_test_scaled)
print("Accuracy:", round(accuracy_score(y_test, y_pred), 2))

# ================= INPUT FROM KAGGLE DATASET =================
row_index = 3   # change index if needed

print("\nInput taken from Kaggle dataset (full row):")
print(full_data.iloc[row_index])

# Prepare input for prediction
sample = full_data.iloc[row_index][
    ["Sleep Duration", "Physical Activity Level", "Stress Level"]
].to_frame().T

sample_scaled = scaler.transform(sample)
prediction = model.predict(sample_scaled)

label_map = {0: "Poor", 1: "Average", 2: "Good"}
predicted_quality = label_map[prediction[0]]

print("\nPredicted Sleep Quality:", predicted_quality)

# ================= SUGGESTIONS =================
print("\nSuggestions / Tips:")

if predicted_quality == "Poor":
    print("- Try reducing screen time by 30 minutes before bed.")
    print("- Increase physical activity during the day.")
    print("- Practice stress-relief techniques like meditation.")

elif predicted_quality == "Average":
    print("- Maintain a consistent sleep schedule.")
    print("- Reduce caffeine intake in the evening.")
    print("- Aim for slightly longer sleep duration.")

else:  # Good
    print("- Maintain your healthy sleep habits.")
    print("- Continue regular physical activity.")
    print("- Keep stress levels low for better sleep quality.")