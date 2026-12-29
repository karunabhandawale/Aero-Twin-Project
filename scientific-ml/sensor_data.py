
import numpy as np
import pandas as pd
import os

# Create data folder
os.makedirs("data", exist_ok=True)

# Actual thermal diffusivity
alpha_true = 0.01

# Generate sensor positions
np.random.seed(42)

x = np.random.uniform(0, 1, 200)
t = np.random.uniform(0, 1, 200)

# Generate temperature readings
temperature = (
    np.exp(-alpha_true * np.pi**2 * t)
    * np.sin(np.pi * x)
)

# Add sensor noise
noise = np.random.normal(0, 0.005, 200)

measured_temperature = temperature + noise

# Create dataset
data = pd.DataFrame({
    "x": x,
    "t": t,
    "temperature": measured_temperature
})

# Save sensor data
data.to_csv("data/sensor_data.csv", index=False)

print("Sensor data generated successfully!")
print(data.head())
print("Total sensor readings:", len(data))
