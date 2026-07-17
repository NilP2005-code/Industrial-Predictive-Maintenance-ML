import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# 1. Load the dataset
df = pd.read_csv("ai4i2020.csv")

# 2. Select your Features (Sensor Inputs) and Target (What to Predict)
# We exclude names/IDs and the target columns themselves from X
features = ['Air temperature [K]', 'Process temperature [K]', 
            'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
X = df[features]
y = df['Machine failure']

# 3. Split the data: 80% for training the AI, 20% to test its accuracy
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Initialize and Train the Random Forest Classifier
print("Training the Predictive Maintenance model... Please wait.")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. Evaluate the model's performance on unseen test data
y_pred = model.predict(X_test)

print("\n================ MODEL PERFORMANCE ================")
print(f"Overall Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred))

# 6. See which sensor is the most critical driver of machine failure
print("================ SENSOR IMPORTANCE ================")
importances = model.feature_importances_
for feature, importance in zip(features, importances):
    print(f"{feature}: {importance * 100:.2f}%")
