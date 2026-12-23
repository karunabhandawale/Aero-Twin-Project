
import torch

print("================================")
print("       AEROTWIN PROJECT")
print("================================")

# Thermal diffusivity
alpha = 0.01

# Initial temperature distribution
T = torch.tensor([
    [100.0, 80.0, 60.0],
    [80.0, 60.0, 40.0],
    [60.0, 40.0, 20.0]
])

print("\nInitial Temperature:")
print(T)

# Calculate average temperature
average = torch.mean(T)

print("\nAverage Temperature:", average.item())

print("\nThermal Diffusivity:", alpha)
