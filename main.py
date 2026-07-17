import pandas as pd

# Load the dataset (make sure the filename matches exactly)
df = pd.read_csv("ai4i2020.csv")

# 1. See what columns the sensors map to
print("--- Dataset Columns ---")
print(df.columns.tolist())

# 2. Look at a snapshot of the raw sensor readings
print("\n--- First 3 Rows of Sensor Data ---")
print(df[['Air temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Machine failure']].head(3))

# 3. See exactly how many times the machines broke down in this log
print("\n--- Breakdown of Machine Failures (0 = Normal, 1 = Failed) ---")
print(df['Machine failure'].value_counts())
