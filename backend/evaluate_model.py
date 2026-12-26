
import torch
import numpy as np
import matplotlib.pyplot as plt

from pinn_model import PINN

alpha = 0.01

# Load trained model
model = PINN()

model.load_state_dict(
    torch.load(
        "models/aerotwin_pinn.pth",
        map_location="cpu"
    )
)

model.eval()

# Test positions
x = np.linspace(0, 1, 100)

# Test time
t = 0.5

inputs = torch.tensor(
    np.column_stack((
        x,
        np.full_like(x, t)
    )),
    dtype=torch.float32
)

# PINN prediction
with torch.no_grad():
    predicted = (
        model(inputs).numpy().flatten()
    )

# Exact solution
actual = (
    np.sin(np.pi * x)
    * np.exp(-alpha * np.pi**2 * t)
)

# Calculate error
mse = np.mean((predicted - actual) ** 2)

print("AEROTWIN MODEL EVALUATION")
print("Mean Squared Error:", mse)

# Plot comparison
plt.figure(figsize=(9, 5))

plt.plot(
    x,
    actual,
    label="Exact Solution"
)

plt.plot(
    x,
    predicted,
    "--",
    label="PINN Prediction"
)

plt.xlabel("Position")
plt.ylabel("Temperature")

plt.title("AeroTwin Model Evaluation")

plt.legend()
plt.grid()

plt.savefig(
    "results/model_comparison.png"
)

plt.show()

print("Evaluation completed!")
