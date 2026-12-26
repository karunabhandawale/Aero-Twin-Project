import os
import torch
import torch.nn as nn
import numpy as np


from pinn_model import PINN
from physics_loss import calculate_physics_loss

torch.manual_seed(42)
np.random.seed(42)

os.makedirs("models", exist_ok=True)

# Create model
model = PINN()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# Generate training points
N = 2000

x_f = torch.rand(N, 1)
t_f = torch.rand(N, 1)

# Initial condition
x_0 = torch.rand(256, 1)
t_0 = torch.zeros_like(x_0)

T_0 = torch.sin(torch.pi * x_0)

# Boundary conditions
t_b = torch.rand(256, 1)

x_left = torch.zeros_like(t_b)
x_right = torch.ones_like(t_b)

epochs = 2000

for epoch in range(epochs):

    optimizer.zero_grad()

    # Physics loss
    loss_physics = calculate_physics_loss(
        model,
        x_f.requires_grad_(True),
        t_f.requires_grad_(True)
    )

    # Initial condition loss
    T_initial = model(
        torch.cat((x_0, t_0), dim=1)
    )

    loss_initial = torch.mean(
        (T_initial - T_0) ** 2
    )

    # Boundary condition loss
    T_left = model(
        torch.cat((x_left, t_b), dim=1)
    )

    T_right = model(
        torch.cat((x_right, t_b), dim=1)
    )

    loss_boundary = (
        torch.mean(T_left ** 2)
        + torch.mean(T_right ** 2)
    )

    # Total loss
    loss = (
        loss_physics
        + loss_initial
        + loss_boundary
    )

    loss.backward()
    optimizer.step()

    if epoch % 200 == 0:
        print(
            f"Epoch: {epoch}, "
            f"Loss: {loss.item():.6f}"
        )

# Save trained model
os.makedirs("models", exist_ok=True)
torch.save(
    model.state_dict(),
    "models/aerotwin_pinn.pth"
)

print("PINN training completed!")
print("Model saved successfully!")
