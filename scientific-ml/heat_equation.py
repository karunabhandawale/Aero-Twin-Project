
import torch

# Thermal diffusivity
alpha = 0.01

# Grid spacing and time step
dx = 1.0
dt = 0.1

# Initial temperature
T = torch.tensor([
    [100., 100., 100., 100., 100.],
    [100.,  20.,  20.,  20., 100.],
    [100.,  20.,  20.,  20., 100.],
    [100.,  20.,  20.,  20., 100.],
    [100., 100., 100., 100., 100.]
])

# Heat diffusion simulation
for step in range(10):

    new_T = T.clone()

    for i in range(1, 4):
        for j in range(1, 4):

            laplacian = (
                T[i+1, j] + T[i-1, j]
                + T[i, j+1] + T[i, j-1]
                - 4 * T[i, j]
            ) / (dx ** 2)

            new_T[i, j] = (
                T[i, j] + alpha * dt * laplacian
            )

    T = new_T

print("Temperature after heat diffusion:")
print(T)
