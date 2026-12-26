
import torch
import numpy as np
import matplotlib.pyplot as plt

from pinn_model import PINN

# Load trained model
model = PINN()

model.load_state_dict(
    torch.load(
        "models/aerotwin_pinn.pth",
        map_location="cpu"
    )
)

model.eval()

# Generate position and time values
x = np.linspace(0, 1, 100)
t = np.linspace(0, 1, 100)

X, Time = np.meshgrid(x, t)

inputs = torch.tensor(
    np.column_stack((X.flatten(), Time.flatten())),
    dtype=torch.float32
)

# Predict temperature
with torch.no_grad():
    T = model(inputs).numpy()

T = T.reshape(100, 100)

# Create results folder
import os
os.makedirs("results", exist_ok=True)

# Plot heatmap
plt.figure(figsize=(9, 6))

plt.imshow(
    T,
    extent=[0, 1, 0, 1],
    origin="lower",
    aspect="auto",
    cmap="hot"
)

plt.colorbar(label="Normalized Temperature")

plt.xlabel("Position")
plt.ylabel("Time")

plt.title("AeroTwin PINN Temperature Distribution")

plt.savefig(
    "results/temperature_distribution.png"
)

plt.show()

print("Temperature prediction completed!")
print("Heatmap saved successfully!")
