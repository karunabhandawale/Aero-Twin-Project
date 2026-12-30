
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------
# 1. Project paths
# --------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "data" / "sensor_data.csv"
RESULTS_DIR = PROJECT_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

# --------------------------------
# 2. Select device
# --------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# --------------------------------
# 3. Define neural network
# --------------------------------

class TemperatureModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(2, 16),
            nn.Tanh(),
            nn.Linear(16, 16),
            nn.Tanh(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.network(x)


model = TemperatureModel().to(device)

# --------------------------------
# 4. Load sensor data
# --------------------------------

data = pd.read_csv(DATA_PATH)

x_data = torch.tensor(
    data["x"].values,
    dtype=torch.float32
).reshape(-1, 1).to(device)

t_data = torch.tensor(
    data["t"].values,
    dtype=torch.float32
).reshape(-1, 1).to(device)

T_data = torch.tensor(
    data["temperature"].values,
    dtype=torch.float32
).reshape(-1, 1).to(device)

print("Sensor data loaded:", len(data))

# --------------------------------
# 5. Unknown thermal diffusivity
# --------------------------------

# Initial guess is 0.005
# The actual value is not used in training.

log_alpha = nn.Parameter(
    torch.tensor(np.log(0.005), dtype=torch.float32,
                 device=device)
)

# --------------------------------
# 6. Optimizer
# --------------------------------

optimizer = torch.optim.Adam(
    [
        {"params": model.parameters(), "lr": 0.001},
        {"params": [log_alpha], "lr": 0.0005}
    ]
)

# --------------------------------
# 7. Training
# --------------------------------

epochs = 4000

for epoch in range(epochs):

    optimizer.zero_grad()

    # Sensor prediction loss
    inputs = torch.cat([x_data, t_data], dim=1)

    predicted_temperature = model(inputs)

    data_loss = torch.mean(
        (predicted_temperature - T_data) ** 2
    )

    # Collocation points
    x_f = torch.rand(
        512, 1, device=device, requires_grad=True
    )

    t_f = torch.rand(
        512, 1, device=device, requires_grad=True
    )

    T_f = model(torch.cat([x_f, t_f], dim=1))

    # First derivatives
    T_t = torch.autograd.grad(
        T_f.sum(), t_f, create_graph=True
    )[0]

    T_x = torch.autograd.grad(
        T_f.sum(), x_f, create_graph=True
    )[0]

    # Second spatial derivative
    T_xx = torch.autograd.grad(
        T_x.sum(), x_f, create_graph=True
    )[0]

    # Learn positive thermal diffusivity
    alpha = torch.exp(log_alpha)

    # Heat equation residual
    residual = T_t - alpha * T_xx

    physics_loss = torch.mean(residual ** 2)

    # Initial temperature condition
    x_initial = torch.rand(128, 1, device=device)
    t_initial = torch.zeros(128, 1, device=device)

    T_initial = model(
        torch.cat([x_initial, t_initial], dim=1)
    )

    expected_initial = torch.sin(np.pi * x_initial)

    initial_loss = torch.mean(
        (T_initial - expected_initial) ** 2
    )

    # Boundary conditions
    t_boundary = torch.rand(128, 1, device=device)

    x_left = torch.zeros(128, 1, device=device)
    x_right = torch.ones(128, 1, device=device)

    T_left = model(torch.cat([x_left, t_boundary], dim=1))
    T_right = model(torch.cat([x_right, t_boundary], dim=1))

    boundary_loss = (
        torch.mean(T_left ** 2)
        + torch.mean(T_right ** 2)
    )

    # Total loss
    total_loss = (
        data_loss
        + physics_loss
        + 5 * initial_loss
        + 5 * boundary_loss
    )

    total_loss.backward()
    optimizer.step()

    if (epoch + 1) % 500 == 0:

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Loss: {total_loss.item():.6f} | "
            f"Alpha: {alpha.item():.6f}"
        )

# --------------------------------
# 8. Final estimated parameter
# --------------------------------

estimated_alpha = torch.exp(log_alpha).item()

print("\nInverse PINN Training Completed!")

print(
    "Estimated Thermal Diffusivity:",
    estimated_alpha
)

# --------------------------------
# 9. Save trained model
# --------------------------------

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "log_alpha": log_alpha.detach().cpu(),
        "estimated_alpha": estimated_alpha
    },
    RESULTS_DIR / "inverse_pinn.pth"
)

print("Model saved successfully!")
