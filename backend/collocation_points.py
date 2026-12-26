
import numpy as np
import os

# Create data folder
os.makedirs("data", exist_ok=True)

# Generate collocation points
N = 2000

x = np.random.uniform(0, 1, N)
t = np.random.uniform(0, 1, N)

# Save points
np.savez(
    "data/collocation_points.npz",
    x=x,
    t=t
)

print("AEROTWIN WEEK 2")
print("Collocation points generated!")
print("Total points:", N)
print("Data saved successfully.")
