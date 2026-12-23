
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# 1. Define the same neural network architecture
class TemperatureModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(3, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)


# 2. Load the trained model
model = TemperatureModel()

model.load_state_dict(
    torch.load("temperature_model.pth", map_location="cpu")
)

model.eval()

print("Trained AeroTwin model loaded successfully!")


# 3. Create X and Y positions
x = np.linspace(0, 1, 100)
y = np.linspace(0, 1, 100)

X_grid, Y_grid = np.meshgrid(x, y)

# Select simulation time
time = 0.2


# 4. Prepare input data
inputs = torch.tensor(
    np.column_stack((
        X_grid.ravel(),
        Y_grid.ravel(),
        np.full(X_grid.size, time)
    )),
    dtype=torch.float32
)


# 5. Predict temperatures
with torch.no_grad():
    predictions = model(inputs)

temperature = predictions.numpy().reshape(100, 100)


# 6. Display temperature heatmap
plt.figure(figsize=(9, 7))

plt.contourf(
    X_grid,
    Y_grid,
    temperature,
    levels=50,
    cmap="inferno"
)

plt.colorbar(label="Predicted Temperature")

plt.title("AeroTwin - Predicted Temperature Distribution")

plt.xlabel("X Position")
plt.ylabel("Y Position")

plt.tight_layout()

plt.savefig("temperature_heatmap.png", dpi=300)

plt.show()

print("Temperature heatmap generated successfully!")
print("Saved as temperature_heatmap.png")
