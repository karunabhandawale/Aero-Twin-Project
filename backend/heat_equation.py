
import numpy as np
import matplotlib.pyplot as plt

# Grid size
size = 50

# Create temperature grid
temperature = np.zeros((size, size))

# Heat source at center
temperature[25, 25] = 100

# Heat diffusion settings
alpha = 0.2
time_steps = 100
dt = 0.1

# Simulate heat diffusion
for step in range(time_steps):

    old = temperature.copy()

    temperature[1:-1, 1:-1] = old[1:-1, 1:-1] + alpha * dt * (
        old[2:, 1:-1] +
        old[:-2, 1:-1] +
        old[1:-1, 2:] +
        old[1:-1, :-2] -
        4 * old[1:-1, 1:-1]
    )

# Display heatmap
plt.imshow(temperature, cmap="hot")
plt.colorbar(label="Temperature")
plt.title("AeroTwin - Heat Diffusion")
plt.xlabel("X Position")
plt.ylabel("Y Position")
plt.show()
